"""The base class for all actors."""

import asyncio
import contextlib
import logging
import uuid
from collections.abc import AsyncIterator, Iterable, Mapping
from functools import partial
from typing import (
    Any,
    ClassVar,
    Literal,
)

from arkitekt_spec.actions import DefinitionInput, Execution, FitsInput
from arkitekt_spec.declare.actors.policy import KEEP, DisconnectPolicy
from arkitekt_spec.declare.actors.types import (
    PreparedDependencyVariables,
    PreparedInjectedVariables,
    PreparedInteractionVariables,
    PreparedStateReturns,
    PreparedStateVariables,
)
from arkitekt_spec.declare.agents.context import (
    PreparedContextReturns,
    PreparedContextVariables,
)
from arkitekt_spec.declare.agents.dependency import dependency_to_protocol
from arkitekt_spec.declare.agents.errors import StateRequirementsNotMet
from arkitekt_spec.declare.descriptors import unmet_state
from arkitekt_spec.declare.errors import STATE_PRECONDITION, BlokRefused
from arkitekt_spec.declare.protocol.types import AnyContext, AnyState
from arkitekt_spec.declare.state.publish import CLEANUP
from arkitekt_spec.declare.structures.registry import StructureRegistry
from arkitekt_spec.declare.task import AssignmentHook, AssignPrompt, Decision, TaskBlok
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr

from arkitekt_runtime import messages
from arkitekt_runtime.actors.dependency import AgentDependencyProxy
from arkitekt_runtime.actors.errors import UnknownMessageError
from arkitekt_runtime.actors.interactions import InteractionsProxy
from arkitekt_runtime.actors.types import Agent
from arkitekt_runtime.agents.lock import LockGroup
from arkitekt_runtime.body import bodies
from arkitekt_runtime.state.observable import Marks, Mutation
from arkitekt_runtime.task import Task

logger = logging.getLogger(__name__)

STATE_REQUIRES_KEY = "@arkitekt/state_requires"
"""The key a workflow records that its ``state_requires`` held under (a ``RECORD``)."""


class Actor(BaseModel):
    """The base class for all actors.

    Actors are the main building blocks of the system and are used to
    perform actions that they receive from the agent. They are responsible for
    processing the actions and sending the results back to the agent.

    Actors are long running processes that are managed by the agent.

    """

    agent: Agent = Field(
        description="The agent that is managing the actor. This is used to send messages to the agent"
    )
    id: str = Field(
        default_factory=lambda: str(uuid.uuid4()), description="The id of the actor"
    )
    model_config = ConfigDict(arbitrary_types_allowed=True)
    running_assignments: dict[str, messages.Assign] = Field(default_factory=dict)
    locks: tuple[str, ...] | None = Field(
        default=None,
        description="The lock keys this actor requires. Locks will be acquired before running.",
    )
    concurrency: Literal["parallel", "serial"] = Field(
        default="serial",
        description="Whether assignments to this actor may run concurrently ('parallel') or one at a time ('serial', the default).",
    )
    policy: DisconnectPolicy = Field(
        default=KEEP,
        description="What happens to this actor's in-flight work when the agent loses its control channel. Defaults to keeping it running.",
    )
    execution: Execution = Field(
        default=Execution.PLAIN,
        description="How the implementation runs: only a WORKFLOW may call other actions.",
    )
    dynamic_asks: bool = Field(
        default=False,
        description="Whether a task may ask through a blok made at ask time, not only through its declared asks.",
    )
    dynamic_calls: bool = Field(
        default=False,
        description="Whether a task may call actions it found at run time, not only its dependencies.",
    )
    dynamic_informs: bool = Field(
        default=False,
        description="Whether a task may show a blok made at inform time, not only the app's own bloks.",
    )

    _running_asyncio_tasks: dict[str, asyncio.Task[None]] = PrivateAttr(
        default_factory=lambda: {}
    )
    _break_futures: dict[str, asyncio.Future[bool]] = PrivateAttr(
        default_factory=lambda: {}
    )
    # Kept apart from the break futures: a pause's resume must never answer a hold.
    _hold_futures: dict[str, asyncio.Future[messages.Decide]] = PrivateAttr(
        default_factory=lambda: {}
    )
    _running_assignment_hooks: dict[str, AssignmentHook] = PrivateAttr(
        default_factory=lambda: {},
    )
    _serial_lock: asyncio.Lock = PrivateAttr(default_factory=asyncio.Lock)
    _task_mutations: dict[str, Mutation] = PrivateAttr(default_factory=dict)
    """Each running task's mutation: the one thing all of its state views write as."""
    _owed_ends: dict[str, messages.FromAgentMessage] = PrivateAttr(default_factory=dict)
    """The end each task being stopped is to be reported with, until it is (see :meth:`_astop`)."""
    _stops: dict[str, asyncio.Task[None]] = PrivateAttr(default_factory=dict)
    """Each task being stopped on the backend's request (see :meth:`_stop_soon`)."""
    stop_grace: float = Field(
        default=5.0,
        description="How long (seconds) a task being stopped is given to unwind before "
        "its end is reported regardless; what it does after that is refused.",
    )

    tests_state_requires: ClassVar[bool] = False
    """Whether this actor class tests an assignment's ``state_requires`` itself. One that
    does not is sent none of them: :meth:`_aon_assign_reporting` refuses such a task
    before ``on_assign``, rather than let it run unchecked."""

    def has_running_tasks(self) -> bool:
        """Whether this actor currently has any assignment in flight."""
        return bool(self._running_asyncio_tasks)

    def install_assignment_hook(self, task_id: str, hook: AssignmentHook) -> None:
        """Install an assignment hook for the given task ID.

        Args:
            task_id (str): The ID of the task to install the hook for.
            hook (AssignmentHook): The hook to install.
        """
        self._running_assignment_hooks[task_id] = hook

    def state_locks(self, assignment: messages.Assign) -> tuple[str, ...]:
        """The locks of the states ``assignment``'s ``state_requires`` test: held with
        the actor's own (:meth:`sync_context`), so the test and the run see one state."""
        return tuple(
            lock
            for requirement in assignment.state_requires
            for lock in self.agent.state_required_locks(requirement.state)
        )

    async def aunmet_state_requires(
        self, assignment: messages.Assign
    ) -> tuple[str, ...]:
        """Every ``state_requires`` of ``assignment`` the agent's state does not hold.

        Called with the locks taken. Empty when there is nothing to test. A workflow
        records that it passed (a ``RECORD`` effect under :data:`STATE_REQUIRES_KEY`), and
        a resume of one that did is not tested again: what its state holds now is its own
        doing. Its journal's steps say nothing here, as ``STARTED`` and the first progress
        are steps taken before the locks.
        """
        if not assignment.state_requires:
            return ()
        resume = assignment.resume
        if resume is not None and any(
            effect.key == STATE_REQUIRES_KEY for effect in resume.effects
        ):
            return ()
        states = await self.agent.aread_states(
            [requirement.state for requirement in assignment.state_requires]
        )
        unmet = unmet_state(assignment.state_requires, states)
        if not unmet and self.execution in (
            Execution.WORKFLOW,
            Execution.WORKFLOW.value,
        ):
            await self.asend(
                message=messages.Effect(
                    task=assignment.task,
                    effect=messages.EffectKind.RECORD,
                    value=True,
                    key=STATE_REQUIRES_KEY,
                )
            )
        return unmet

    @contextlib.asynccontextmanager
    async def sync_context(
        self,
        task_id: str,
        interface: str,
        extra_locks: Iterable[str] = (),
        above: Mapping[str, str] | None = None,
    ) -> AsyncIterator[None]:
        """Context manager that holds the actor's locks while an assignment runs.

        Acquisition order is fixed (see the deadlock invariants documented in
        ``rekuest.agents.lock``): the actor's private serial lock first —
        only when ``concurrency="serial"`` — then the shared lock keys, sorted
        by key. The serial lock is uncontended outside this actor, so shared
        keys are only held while an assignment actually runs, never while it is
        queued behind the actor. None of the locks are reentrant: an assignment
        that re-enters this actor or calls another implementation requiring one
        of its keys will deadlock.

        Args:
            task_id: The ID of the task.
            interface: The interface name for this actor.
            extra_locks: Keys held beside the actor's own for this assignment: the
                locks of the states its ``state_requires`` test, so the state cannot
                change between the test and the run. Taken in the same sorted group.
            above: The locks a task above this one has, by key: it runs under them.

        Yields:
            None after all locks are acquired.
        """
        keys = sorted({*(self.locks or ()), *extra_locks})
        async with contextlib.AsyncExitStack() as stack:
            if self.concurrency == "serial":
                await stack.enter_async_context(self._serial_lock)

            if keys:
                lock_group = LockGroup(
                    locks=self.agent.get_locks_for_keys(keys),
                    task_id=task_id,
                    above=above,
                )
                await stack.enter_async_context(lock_group)

            try:
                yield
            except asyncio.CancelledError:
                # Stopped, and unwound: the body's own cleanup is done and was the
                # task's. Its end is reported here, before the locks are released.
                await self._areport_owed_end(task_id)
                raise

    async def on_resume(self, resume: messages.Resume) -> None:
        """A function that is called once the actor is resumed from a paused state.
        This can be used to re-initialize the actor after a pause.

        Args:
            resume (Resume): The resume message containing the information about the
                actor that was resumed.
        """
        if resume.task in self._running_assignment_hooks:
            pause_hook = self._running_assignment_hooks[resume.task]
            if pause_hook.kind == "resume":
                logger.info(
                    f"Calling pause hook {pause_hook.id} for task {resume.task}"
                )
                await pause_hook.hook(resume)

        if resume.task in self._break_futures:
            self._break_futures[resume.task].set_result(True)
            if resume.step:
                # Step: resume only until the next breakpoint by re-arming the
                # break future (the equivalent of the former standalone Step).
                self._break_futures[resume.task] = asyncio.Future()
            else:
                del self._break_futures[resume.task]
        else:
            logger.warning(
                f"Actor {self.id} was resumed but no break future was found for {resume.task}"
            )

    async def asend(
        self,
        message: messages.FromAgentMessage,
    ) -> None:
        """A function to send a message to the agent. This is used to send messages
        to the agent from the actor.

        Args:
            message (ToAgentMessage): The message to send
        """
        await self.agent.asend(self, message=message)

    async def on_pause(self, pause: messages.Pause) -> None:
        """A function that is called once the actor is paused. This can be used to
        clean up resources or stop any ongoing tasks.

        Args:
            pause (Pause): The pause message containing the information about the
                actor that was paused.
        """
        if pause.task in self._running_assignment_hooks:
            pause_hook = self._running_assignment_hooks[pause.task]
            if pause_hook.kind == "pause":
                logger.info(f"Calling pause hook {pause_hook.id} for task {pause.task}")
                await pause_hook.hook(pause)

        if pause.task in self._break_futures:
            logger.warning(
                f"Actor {self.id} was paused but a break future was already set for {pause.task}"
            )
            return

        self._break_futures[pause.task] = asyncio.Future()

    async def on_assign(
        self,
        assignment: messages.Assign,
    ) -> None:
        """A function that is called once the actor is assigned a task. This is used to
        process the task and send the results back to the agent.

        Args:
            assignment (messages.Assign): The assignment message containing the information about the
             assignment.
            collector (TaskCollector): A collector that is used to collect the results of the assignment.

        Raises:
            NotImplementedError: Needs to be overwritten in Actor subclass. Never use this class directly
        """
        raise NotImplementedError(
            "Needs to be owerwritten in Actor Subclass. Never use this class directly"
        )

    async def apass(self, message: messages.ToAgentMessage) -> None:
        """A function that is called once the actor is passed a message. This is used to
        process the message and send the results back to the agent.

        Args:
            self (Self): A reference to the actor instance.
            message (messages.FromAgentMessage):   The message to process.
        """
        await self.aprocess(message)

    async def acancel(self) -> None:
        """A function to cancel the actor. This is used to cancel the actor and
        stop listening for messages from the agent.
        """
        logger.info(f"Cancelling Actor {self.id}")
        await self._astop_all(
            "Cancelled trhough application (this is not nice from the application and will be regarded as an error)",
            prune=False,
        )

    async def _astop_all(self, error: str, prune: bool) -> int:
        """Cancel every running assignment, await each, and report ``Critical(error)``.

        The mechanism shared by :meth:`acancel` and :meth:`acancel_for_policy`; the
        two differ in wording and in whether the bookkeeping is pruned (see the
        latter's docstring for why).

        Returns:
            How many assignments were stopped.
        """
        running = list(self._running_asyncio_tasks.items())
        stopped = 0
        for key, task in running:
            try:
                # No grace: a teardown and a safety stop are bounded as a whole, so
                # the end is said at once, and what the task still does is refused.
                await self._astop(
                    key, task, messages.Critical(task=key, error=error), grace=0
                )
            except asyncio.CancelledError:
                logger.info(f"Task {key} was cancelled. Set Critical")
                stopped += 1
            except Exception:  # noqa: BLE001 — the body failed on its way out
                logger.error("Task %s errored while being stopped", key, exc_info=True)
            if prune:
                self._running_asyncio_tasks.pop(key, None)
                self.running_assignments.pop(key, None)
        return stopped

    def task_mutation(self, assignment: Any) -> Mutation:  # noqa: ANN401 - messages.Assign
        """What the assignment's task changes states as: one mutation for all of its
        views, so what is said of the task (it is cleaning up, what its changes are
        for) is said of every patch it writes."""
        if assignment is None:
            return Mutation()
        mutation = self._task_mutations.get(assignment.task)
        if mutation is None:
            mutation = self._task_mutations[assignment.task] = Mutation(
                correlation_id=assignment.task,
                gate=self._task_gate(assignment),
                marks=Marks(),
            )
        return mutation

    def _task_gate(self, assignment: Any) -> Any:  # noqa: ANN401 - TaskGate | None
        """The gate of the assignment's task: its state changes are refused after its end."""
        task_gate = getattr(self.agent, "task_gate", None)
        if assignment is None or task_gate is None:
            return None
        return task_gate(assignment.task)

    async def _astop(
        self,
        task_id: str,
        task: asyncio.Task[None],
        end: messages.FromAgentMessage,
        grace: float | None = None,
    ) -> None:
        """Cancel a running assignment, let it unwind, and report ``end``.

        The end is reported once the body has unwound, so what its cleanup does (a
        ``finally`` putting a state back) is still the task's and is recorded before
        the end. It is reported by the task itself, on its way out of
        :meth:`sync_context`: after the body, before its locks are released (the
        end comes before its ``UNLOCK``). A task stopped before it got that far
        (queued behind a lock) is reported here once it is gone.

        A body that does not unwind within ``grace`` (``stop_grace`` unless given)
        has its end reported regardless: that closes the task's gate, and whatever it still does is
        refused. Raises what awaiting the task raises (``CancelledError`` for one
        that stopped as asked).
        """
        grace = self.stop_grace if grace is None else grace
        self._owed_ends.setdefault(task_id, end)
        mutation = self._task_mutations.get(task_id)
        if mutation is not None and mutation.marks is not None:
            # From here on the task is on its way out: what it still writes is cleanup.
            mutation.marks.lifecycle = CLEANUP
        task.cancel()
        if grace > 0:
            _, unwinding = await asyncio.wait({task}, timeout=grace)
            if unwinding:
                logger.warning(
                    "Task %s did not unwind within %ss of being stopped: its end is "
                    "reported now, and what it still does is refused",
                    task_id,
                    grace,
                )
        await self._areport_owed_end(task_id)
        await task

    async def _areport_owed_end(self, task_id: str) -> None:
        """Report the end ``task_id`` is being stopped with, once."""
        end = self._owed_ends.pop(task_id, None)
        if end is not None:
            await self.agent.asend(self, message=end)

    async def ahold(
        self,
        task_id: str,
        message: str,
        details: dict[str, Any] | None = None,
        prompt: AssignPrompt | None = None,
        blok: TaskBlok | None = None,
    ) -> Decision:
        """Hold ``task_id`` until a person decides (``task.hold``), or answers through
        ``blok`` (``task.ask``).

        HELD goes out with why, and the task waits until the server's DECIDE comes: a
        person's answer, or auto-mode's approval. A cancel ends the wait. A blok the server
        cannot make comes back as BLOK_REFUSED, raised here as :class:`BlokRefused`.
        """
        future: asyncio.Future[messages.Decide] = (
            asyncio.get_running_loop().create_future()
        )
        self._hold_futures[task_id] = future
        try:
            await self.agent.asend(
                self,
                message=messages.Held(
                    task=task_id,
                    message=message,
                    prompt=prompt,
                    details=details,
                    blok=blok,
                ),
            )
            decide = await future
        finally:
            self._hold_futures.pop(task_id, None)
        return Decision(
            approved=decide.approved,
            answer=decide.answer,
            auto=decide.auto,
            values=decide.values,
        )

    async def ainform(
        self,
        task_id: str,
        blok: TaskBlok,
        message: str | None = None,
        name: str | None = None,
    ) -> None:
        """Show a person ``blok`` while ``task_id`` goes on (``task.inform``), live when it has
        a ``name``. Nothing waits: a refusal, should one come, is logged
        (:meth:`on_blok_refused`)."""
        await self.agent.asend(
            self,
            message=messages.Inform(
                task=task_id, message=message, blok=blok, inform=name
            ),
        )

    async def on_blok_refused(self, refused: messages.BlokRefused) -> None:
        """A blok ``refused.task`` sent could not be made: the ask waiting on it raises
        :class:`BlokRefused`; an inform's is only logged, as nothing waits for it."""
        future = self._hold_futures.get(refused.task)
        if refused.inform is not None or future is None or future.done():
            logger.warning(
                "The blok task %s showed was refused: %s", refused.task, refused.reason
            )
            return
        future.set_exception(BlokRefused(refused.reason, task=refused.task))

    async def on_decide(self, decide: messages.Decide) -> None:
        """Answer the hold ``decide.task`` waits in."""
        future = self._hold_futures.get(decide.task)
        if future is None or future.done():
            logger.warning(
                f"Actor {self.id} got a decision for {decide.task}, which holds for none"
            )
            return
        future.set_result(decide)

    async def abreak(self, task_id: str) -> bool:
        """A function to pause the actor. This is used to instruct the actor to
        stop processing the assignment at the current time
        """
        if task_id in self._break_futures:
            logger.debug(f"Breaking on task_id {task_id}")
            await self.agent.asend(
                self,
                message=messages.Paused(
                    task=task_id,
                ),
            )
            await self._break_futures[task_id]
            await self.agent.asend(
                self,
                message=messages.Resumed(
                    task=task_id,
                ),
            )
            return True
        else:
            logger.debug(
                f"Currently no break future for {task_id} was found. Wasn't paused"
            )
            return False

    def assign_task_done(self, task_id: str, task: asyncio.Task[None]) -> None:
        """Called once an assignment task finishes, however it finished.

        This prunes ``_running_asyncio_tasks``. Nothing used to: the map was only
        ever cleared on the explicit Cancel/Interrupt paths, so a task that simply
        ran to completion stayed in it forever. That made :meth:`acheck_task` answer
        "still running" for work that had finished hours earlier — which is the
        answer the agent gives the backend when it inquires about task liveness
        after a reconnect — and leaked an entry per assignment besides.

        Args:
            task_id: The assignment this task was running.
            task: The task that finished.
        """
        logger.info(f"Assign task is done: {task}")
        # ``pop`` rather than ``del``: done callbacks run via ``call_soon``, so the
        # Cancel/Interrupt paths can and do race this one, and either may get there
        # first.
        self._running_asyncio_tasks.pop(task_id, None)
        self.running_assignments.pop(task_id, None)
        # These two are keyed per task as well and used to outlive it: a task that
        # was cancelled while paused kept its break future, and every task kept
        # its hook.
        self._running_assignment_hooks.pop(task_id, None)
        self._break_futures.pop(task_id, None)
        self._task_mutations.pop(task_id, None)
        try:
            task.result()
        except asyncio.CancelledError:
            pass
        except Exception as e:
            logger.error(f"Assign task {task} failed with exception {e}", exc_info=True)

    async def acancel_for_policy(self, reason: str) -> int:
        """Stop this actor's in-flight work because the disconnect policy says so.

        Deliberately *not* :meth:`acancel`. That one reports ``Critical`` with "this
        is not nice from the application", which is the right thing to say about a
        teardown that interrupts work but the wrong thing to say about a deliberate
        safety stop — and its wording is pinned by the teardown tests. This one also
        prunes ``_running_asyncio_tasks``, which :meth:`acancel` does not: a policy
        kill is followed by a reconnect, and a stale entry there would make the
        agent answer "still running" to the backend's liveness inquiry about a task
        it had just killed.

        Args:
            reason: Human-readable cause, reported to the backend.

        Note the whole call is bounded by the agent's ``actor_cancel_timeout``, and
        each task's terminal report is awaited in turn — so an actor holding many
        assignments while the socket is mid-reconnect can exhaust that budget and
        have the remainder abandoned.

        Returns:
            How many assignments were stopped.
        """
        if not self._running_asyncio_tasks:
            return 0

        logger.warning(
            "Actor %s stopping %d assignment(s): %s",
            self.id,
            len(self._running_asyncio_tasks),
            reason,
        )
        return await self._astop_all(reason, prune=True)

    async def acheck_task(self, task_id: str) -> bool:
        """A function to check if the assignment is still running. This is used to
        check if the assignment is still running and if it is still valid.

        Args:
            id (str): The id of the assignment to check.
        Returns:
            bool: True if the assignment is still running, False otherwise.
        """
        if task_id in self._running_asyncio_tasks:
            return True
        return False

    def _stop_soon(
        self,
        task_id: str,
        terminal: type[messages.Cancelled] | type[messages.Interrupted],
        verb: str,
    ) -> None:
        """Stop a task beside the agent's message loop, never in it.

        What the body waits for on its way out (the end of a task it called) comes in
        through that loop, as does everything for the agent's other tasks. Told again
        while it unwinds, a task is left to it: ``stop_grace`` bounds its end.
        """
        if task_id in self._stops:
            logger.info("Task %s is already being stopped", task_id)
            return
        stop = asyncio.create_task(self._astop_task(task_id, terminal, verb))
        self._stops[task_id] = stop
        stop.add_done_callback(lambda _: self._stops.pop(task_id, None))

    async def _astop_task(
        self,
        task_id: str,
        terminal: type[messages.Cancelled] | type[messages.Interrupted],
        verb: str,
    ) -> None:
        """Stop one running assignment on the backend's request and report ``terminal``.

        ``Cancel`` and ``Interrupt`` differ only in the terminal message they owe the
        backend; the mechanism — cancel the task, let it unwind, report — is the same
        (:meth:`_astop`).
        """
        if task_id not in self._running_asyncio_tasks:
            logger.error(
                f"Actor for {self}: Received {verb} for unknown task {task_id}"
            )
            return

        task = self._running_asyncio_tasks[task_id]
        if task.done():
            logger.warning(f"Race Condition: Task was already done before {verb}")
            await self.agent.asend(self, message=terminal(task=task_id))
            return

        try:
            await self._astop(task_id, task, terminal(task=task_id))
        except asyncio.CancelledError:
            logger.info(
                f"Task {task_id} was {verb} through arkitekt. Reported {terminal.__name__}"
            )
        except Exception:  # noqa: BLE001 — the body failed on its way out
            logger.error("Task %s errored while being %s", task_id, verb, exc_info=True)
        self._running_asyncio_tasks.pop(task_id, None)

    async def _aon_assign_reporting(self, assignment: messages.Assign) -> None:
        """Run :meth:`on_assign`, guaranteeing the backend hears how it ended.

        ``on_assign`` reports the failures it anticipates (bad inputs, the function
        raising). Anything it does *not* anticipate — a missing state or context when
        resolving the function's locals, no bound app, a lock or publisher that fails
        on entry — used to escape into the task, where :meth:`assign_task_done` only
        logged it. The backend was never told, and the task sat there forever with a
        perfectly healthy-looking agent. This is the net under every ``on_assign``,
        whichever actor class implements it.

        It also reports ``STARTED`` first, for every actor class: it is the task's step 1,
        and until it arrives the server still counts the task as QUEUED, so an idempotent
        task whose agent dies is taken for one already re-queued and never re-dispatched.
        """
        try:
            await self.asend(message=messages.Started(task=assignment.task))
            if assignment.state_requires and not self.tests_state_requires:
                await self.asend(
                    message=messages.Failed(
                        task=assignment.task,
                        error=f"{type(self).__name__} does not test state requirements",
                        code=STATE_PRECONDITION,
                    )
                )
                return
            await self.on_assign(assignment)
        except asyncio.CancelledError:
            current = asyncio.current_task()
            if current is None or current.cancelling():
                raise  # Cancel/Interrupt/teardown report their own terminal message
            # Nobody cancelled this task: the body let a cancellation of its own out
            # (a future or a thread it awaited was cancelled). Without this the task
            # would end here and the backend would never hear of it.
            logger.error(
                f"Assignment {assignment.task} on {assignment.interface} raised a "
                "cancellation nobody asked for",
                exc_info=True,
            )
            await self.asend(
                message=messages.Critical(
                    task=assignment.task,
                    error="The task was cancelled from inside itself, not by a cancel request",
                )
            )
        except Exception as e:
            logger.critical(
                f"Assignment {assignment.task} on {assignment.interface} failed "
                "outside the actor's own error handling",
                exc_info=True,
            )
            await self.asend(
                message=messages.Critical(
                    task=assignment.task,
                    error=f"{type(e).__name__}: {e}",
                )
            )

    async def aprocess(self, message: messages.ToAgentMessage) -> None:
        """A function to process the message. This is used to process the message
        and send the results back to the agent.


        Args:
            message (messages.ToAgentMessage): The message to process.
        """

        logger.info(f"Actor for {self.id}: Received {message}")

        if isinstance(message, messages.Assign):
            if message.step:
                # We are creating a break future already
                logger.debug(f"Creating break future for task {message.task} in step")
                self._break_futures[message.task] = asyncio.Future()

            task = asyncio.create_task(self._aon_assign_reporting(message))

            task.add_done_callback(partial(self.assign_task_done, message.task))
            self._running_asyncio_tasks[message.task] = task

        elif isinstance(message, messages.Cancel):
            self._stop_soon(message.task, messages.Cancelled, "cancelled")

        elif isinstance(message, messages.Interrupt):
            self._stop_soon(message.task, messages.Interrupted, "interrupted")

        elif isinstance(message, messages.Pause):
            await self.on_pause(message)

        elif isinstance(message, messages.Resume):
            await self.on_resume(message)

        elif isinstance(message, messages.Decide):
            await self.on_decide(message)

        elif isinstance(message, messages.BlokRefused):
            await self.on_blok_refused(message)

        else:
            raise UnknownMessageError(f"{message}")


class SerializingActor(Actor):
    """A serializing actor is an actor that will
    serialize and deserialize the arguments and return values
    of the assignments it receives.

    """

    definition: DefinitionInput = Field(
        description="The definition of the actor, describing what arguents and return values it provides"
    )
    state_returns: PreparedStateReturns = Field(
        description="The state returns of the actor"
    )
    state_variables: PreparedStateVariables = Field(
        description="The state variables of the actor"
    )
    dependency_variables: PreparedDependencyVariables = Field(
        description="The dependency variables of the actor"
    )
    interaction_variables: PreparedInteractionVariables = Field(
        default_factory=PreparedInteractionVariables,
        description="The parameters annotated with an interactions protocol, each handed a proxy that asks or shows",
    )
    context_variables: PreparedContextVariables = Field(
        description="The context variables of the actor"
    )
    context_returns: PreparedContextReturns = Field(
        description="The context returns of the actor"
    )
    injected_variables: PreparedInjectedVariables = Field(
        default_factory=PreparedInjectedVariables,
        description="The parameters that receive the app the agent is bound to",
    )

    structure_registry: StructureRegistry = Field(
        default_factory=StructureRegistry,
        description="The structure regsistry to use for this actor",
    )
    fits: tuple[FitsInput, ...] = Field(
        default=(),
        description="What this implementation can handle per argument, tested once they are expanded.",
    )
    expand_inputs: bool = Field(
        default=True,
        description="Whether to expand the inputs of the actor. Can overwrite the default behaviour of the actor to expand the inputs with the structure registry.",
    )
    shrink_outputs: bool = Field(
        default=True,
        description="Whether to shrink the outputs of the actor. Can overwrite the default behaviour of the actor to shrink the outputs with the structure registry.",
    )

    async def aget_locals(
        self,
        assignment: Any = None,  # noqa: ANN401 - messages.Assign
    ) -> tuple[Mapping[str, AnyContext], Mapping[str, AnyState]]:
        """The contexts and states the function asked for, keyed by parameter."""

        state_kwargs: Mapping[str, AnyContext | AnyState] = {}
        context_kwargs: Mapping[str, AnyContext] = {}

        for key, interface in self.context_variables.context_variables.items():
            try:
                context_kwargs[key] = await self.agent.aget_context(interface)
            except KeyError as e:
                raise StateRequirementsNotMet(f"State requirements not met: {e}") from e

        for key, interface in self.state_variables.write_state_variables.items():
            try:
                state_kwargs[key] = await self.agent.aget_write_proxy(
                    interface, self.task_mutation(assignment)
                )
            except KeyError as e:
                raise StateRequirementsNotMet(f"State requirements not met: {e}") from e

        for key, interface in self.state_variables.read_only_variables.items():
            try:
                state_kwargs[key] = await self.agent.aget_read_only_proxy(interface)
            except KeyError as e:
                raise StateRequirementsNotMet(f"State requirements not met: {e}") from e

        return context_kwargs, state_kwargs

    async def aget_dependency_locals(
        self, task: Task
    ) -> Mapping[str, AgentDependencyProxy | InteractionsProxy]:
        """A proxy for every parameter annotated with a declared protocol, made
        for ``task``: its calls are children of that task and leave over this
        actor's agent. A parameter annotated with an interactions protocol gets one
        whose asks hold that task and whose informs show beside it.

        Raises:
            StateRequirementsNotMet: If a parameter's protocol is not declared on
                this actor's structure registry.
        """
        proxies: dict[str, AgentDependencyProxy | InteractionsProxy] = {}
        for key, cls in self.dependency_variables.dependency_variables.items():
            try:
                protocol = dependency_to_protocol(cls, self.structure_registry)
            except KeyError as e:
                raise StateRequirementsNotMet(f"State requirements not met: {e}") from e
            proxies[key] = AgentDependencyProxy(
                key,
                protocol,
                task=task,
                agent=self.agent,
                structure_registry=self.structure_registry,
            )
        for key, cls in self.interaction_variables.interaction_variables.items():
            try:
                interactions = self.structure_registry.interactions_for(cls)
            except KeyError as e:
                raise StateRequirementsNotMet(f"State requirements not met: {e}") from e
            proxies[key] = InteractionsProxy(
                key, interactions, task=task, structure_registry=self.structure_registry
            )
        return proxies

    async def aget_injected_locals(self, task: Task | None = None) -> Mapping[str, Any]:
        """The Task, and the app's clients, keyed by every parameter that asked
        for them by annotation. ``task`` is the one the actor made for this
        assignment; the dependency proxies are made for the same object.

        A client is handed out as itself -- one shared instance per app:
        one client is shared by every concurrent task, so the view is what lets
        what it does be attributed to this one (mikro stamps the task's token on
        its requests, rekuest parents its calls to the task).

        Raises:
            StateRequirementsNotMet: If the function asks for a client the agent's
                app does not have, or for its Task outside an assignment. Passing
                ``None`` instead would only move the failure into the function
                body, away from its cause.
        """
        wanted = self.injected_variables
        if wanted.count == 0:
            return {}

        from arkitekt_spec.declare.routes import trajectory

        if task is None and wanted.task_variables:
            raise StateRequirementsNotMet(
                f"'{self.definition.name}' asks for its Task, but it is not being "
                "run for an assignment."
            )

        kwargs: dict[str, Any] = {key: task for key in wanted.task_variables}
        # The agent refused to start with anything but the declared class, so the
        # instance is what the annotation promised.
        kwargs.update(
            {key: self.agent.app_context for key in wanted.app_context_variables}
        )
        # A route is bound when the robot is called with it (`arm.carry(holder, route)`), not here.
        kwargs.update(
            {
                key: trajectory(route, multi)
                for key, (route, multi) in wanted.route_variables.items()
            }
        )
        kwargs.update(
            bodies(wanted.body_variables, self.agent, task.id if task else None)
        )
        if not wanted.service_client_variables and not wanted.setting_variables:
            return kwargs

        from arkitekt_spec.declare.agents.types import resolve_clients
        from arkitekt_spec.declare.settings import resolve_settings

        app = await self.agent.aget_bound_app()
        kwargs.update(
            resolve_settings(
                wanted.setting_variables, app, whose=f"'{self.definition.name}'"
            )
        )
        kwargs.update(
            resolve_clients(
                wanted.service_client_variables,
                app,
                whose=f"'{self.definition.name}'",
                task=task,
            )
        )
        return kwargs


Actor.model_rebuild()
SerializingActor.model_rebuild()
