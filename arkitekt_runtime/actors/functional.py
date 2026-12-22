"""Functional actors for rekuest"""

import asyncio
import logging
from collections.abc import AsyncGenerator, Callable
from typing import Any

from arkitekt_spec.declare.errors import (
    MEMORY_FULL,
    OBJECT_GONE,
    STATE_PRECONDITION,
    MemoryFull,
    NonDeterministicWorkflow,
    ObjectGone,
)
from arkitekt_spec.declare.routes import Trajectory
from arkitekt_spec.declare.structures.errors import SerializationError
from arkitekt_spec.scalars import Identifier
from koil.bridge import iterate_threaded, run_threaded  # type: ignore

from arkitekt_runtime import messages
from arkitekt_runtime.actors.base import SerializingActor
from arkitekt_runtime.actors.debug import capture_to_list
from arkitekt_runtime.actors.helper import AssignmentHelper
from arkitekt_runtime.actors.types import ActorContext
from arkitekt_runtime.locks import AgentMover
from arkitekt_runtime.messages import Assign
from arkitekt_runtime.postmans.types import ReplaysCalls
from arkitekt_runtime.structures.serialization.actor import (
    expand_inputs,
    shrink_outputs,
)
from arkitekt_runtime.task import Task
from arkitekt_runtime.task_scope import enter_task_scopes

logger = logging.getLogger(__name__)

#: A strategy that invokes the wrapped callable and yields its result(s).
ResultIterator = Callable[..., AsyncGenerator[Any, None]]


class _Shelving:
    """Shelves what one result holds, and takes it back if the result cannot be sent: nobody
    has a reference to it then, so nobody could collect it."""

    def __init__(self, agent: ActorContext) -> None:
        self._agent = agent
        self._drawers: list[str] = []
        self._undone = False

    async def aput_on_shelve(
        self,
        identifier: Identifier,
        value: Any,  # noqa: ANN401
    ) -> str:
        drawer = await self._agent.aput_on_shelve(identifier, value)
        if self._undone:  # the rest of a result that already failed
            await self._agent.acollect(drawer)
        else:
            self._drawers.append(drawer)
        return drawer

    async def aget_from_shelve(self, key: str) -> Any:  # noqa: ANN401
        return await self._agent.aget_from_shelve(key)

    async def aundo(self) -> None:
        self._undone = True
        while self._drawers:
            await self._agent.acollect(self._drawers.pop())


class FunctionalActor(SerializingActor):
    """An actor that wraps a plain callable (``assign``).

    Functional actors run the wrapped callable through a single assignment
    pipeline: expand inputs, inject state/context/dependency locals, execute,
    shrink each result, and publish Yield/Done events.

    How the callable is invoked and iterated is supplied as an ``iterator``
    strategy (see :data:`FUNC`, :data:`GEN`, :data:`THREADED_FUNC`,
    :data:`THREADED_GEN`) rather than via subclassing — async vs sync and
    single-value vs generator only differ in that one step.
    """

    assign: Callable[..., Any]
    iterator: "ResultIterator"

    tests_state_requires = True

    def aiterate_results(self, **params: dict[str, Any]) -> AsyncGenerator[Any, None]:
        """Invoke the wrapped callable and yield its result(s)."""
        return self.iterator(self.assign, **params)

    async def on_assign(
        self,
        assignment: Assign,
    ) -> None:
        """This method is called when the actor is assigned to a task"""

        impl_id = (
            f"implementation '{self.definition.name}' "
            f"(interface={assignment.interface}, action={assignment.action}, "
            f"task={assignment.task})"
        )

        # Progress 0, saying nothing: a message here is the runtime's, not the
        # action's, and the server keeps the latest message as the task's own
        # (a finished task read "Queued for running" when its body said nothing).
        await self.asend(
            message=messages.Progress(
                task=assignment.task,
                progress=0,
            )
        )

        async with self.sync_context(
            assignment.task,
            assignment.interface,
            self.state_locks(assignment),
            {held.key: held.task for held in assignment.held_locks},
        ):
            unmet = await self.aunmet_state_requires(assignment)
            if unmet:
                await self.asend(
                    message=messages.Failed(
                        task=assignment.task,
                        error="The agent's state does not match: " + "; ".join(unmet),
                        code=STATE_PRECONDITION,
                    )
                )
                return

            # Expansion goes through the clients this actor's structure registry
            # was bound to. The body gets one Task per assignment, and its
            # dependency proxies and client views are made for that same object.
            try:
                input_kwargs = await expand_inputs(
                    self.definition,
                    assignment.args,
                    structure_registry=self.structure_registry,
                    shelver=self.agent,
                    skip_expanding=not self.expand_inputs,
                    fits=self.fits,
                )
            except Exception as ex:
                logger.critical(
                    f"Input serialization error in {impl_id}", exc_info=True
                )
                await self.asend(
                    message=messages.Failed(
                        task=assignment.task,
                        error=str(ex),
                        code=OBJECT_GONE if isinstance(ex, ObjectGone) else None,
                    )
                )
                return

            for value in input_kwargs.values():
                if isinstance(value, Trajectory):
                    value.moved_by(AgentMover(self.agent, assignment.task))

            context_kwargs, state_kwargs = await self.aget_locals(assignment)
            task = Task(AssignmentHelper(assignment=assignment, actor=self))
            dependency_kwargs = await self.aget_dependency_locals(task)
            injected_kwargs = await self.aget_injected_locals(task)

            params: dict[str, Any] = {
                **input_kwargs,
                **context_kwargs,
                **state_kwargs,
                **dependency_kwargs,
                **injected_kwargs,
            }

            logs: list[str] = []

            async def aflush_captured_logs() -> None:
                if logs and assignment.capture:
                    await self.asend(
                        message=messages.Log(
                            task=assignment.task,
                            message="".join(logs),
                            level="INFO",
                        )
                    )

            try:
                # Everything the body does belongs to this task: the clients it
                # was handed read the task from the scopes their runtime asked for
                # (rath's, for rekuest's agent) rather than being handed a per-task
                # copy of themselves. The scopes unwind on every exit, including the
                # `return`s below and any exception, so a task never outlives the
                # assignment it belongs to.
                with enter_task_scopes(getattr(self.agent, "task_scopes", ()), task):
                    async with capture_to_list(logs, self.agent, assignment):
                        async for returns in self.aiterate_results(**params):
                            shelving = _Shelving(self.agent)
                            try:
                                returns = await shrink_outputs(
                                    self.definition,
                                    returns,
                                    structure_registry=self.structure_registry,
                                    shelver=shelving,
                                    skip_shrinking=not self.shrink_outputs,
                                )
                            except asyncio.CancelledError:
                                await shelving.aundo()
                                raise
                            except (SerializationError, MemoryFull) as ex:
                                await shelving.aundo()
                                logger.critical(
                                    f"Output serialization error in {impl_id}",
                                    exc_info=True,
                                )
                                await self.asend(
                                    message=messages.Failed(
                                        task=assignment.task,
                                        error=str(ex),
                                        code=MEMORY_FULL
                                        if isinstance(ex, MemoryFull)
                                        else None,
                                    )
                                )
                                return

                            await self.asend(
                                message=messages.Yield(
                                    task=assignment.task,
                                    returns=returns,
                                )
                            )

                # A resumed run that ends without a call its earlier run made took another path.
                postman = self.agent.caller_postman
                left = (
                    postman.unclaimed_calls(assignment.task)
                    if isinstance(postman, ReplaysCalls)
                    else []
                )
                if left:
                    raise NonDeterministicWorkflow(
                        f"Task {assignment.task}: the resumed run ended without making {left}, "
                        "which the run it resumes had made."
                    )

                await aflush_captured_logs()

                await self.asend(
                    message=messages.Completed(
                        task=assignment.task,
                    )
                )

            except Exception as ex:
                await aflush_captured_logs()

                logger.critical(f"Task error in {impl_id}", exc_info=True)
                await self.asend(
                    message=messages.Critical(
                        task=assignment.task,
                        error=str(ex),
                    )
                )
                return


async def _func_iterator(
    assign: Callable[..., Any], **params: Any
) -> AsyncGenerator[Any, None]:
    """Await an async function and yield its single result."""
    yield await assign(**params)


async def _gen_iterator(
    assign: Callable[..., Any], **params: Any
) -> AsyncGenerator[Any, None]:
    """Iterate an async generator function."""
    async for returns in assign(**params):
        yield returns


async def _threaded_func_iterator(
    assign: Callable[..., Any], **params: Any
) -> AsyncGenerator[Any, None]:
    """Run a sync function in a worker thread and yield its result."""
    yield await run_threaded(assign, **params)


async def _threaded_gen_iterator(
    assign: Callable[..., Any], **params: Any
) -> AsyncGenerator[Any, None]:
    """Iterate a sync generator function from a worker thread."""
    async for returns in iterate_threaded(assign, **params):
        yield returns


#: Strategy for an async function.
FUNC: "ResultIterator" = _func_iterator
#: Strategy for an async generator function.
GEN: "ResultIterator" = _gen_iterator
#: Strategy for a sync function (run in a worker thread).
THREADED_FUNC: "ResultIterator" = _threaded_func_iterator
#: Strategy for a sync generator function (run in a worker thread).
THREADED_GEN: "ResultIterator" = _threaded_gen_iterator
