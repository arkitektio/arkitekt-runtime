"""The task an action is running for, handed to it by annotation.

    def segment(image: ArrayDataset, task: Task, mikro: Mikro):
        task.progress(10, "thresholding")
        mask = mikro.threshold(image)   # attributed to this task automatically
        ...

A ``Task`` is about the task only: what it is (id, user, org, token) and what
it reports (logs, progress, pause points, hooks, and the effects -- ``now()``,
``random(n)``, ``sleep(seconds)`` -- it takes from outside itself). The app's clients are services
and are injected as their own parameters -- the one shared instance of each, not
a per-task copy. What attributes their requests to this task is
:data:`rath.task.current_task`, which the actor sets around the body. A task
knows no service: it speaks the agent protocol (:mod:`rekuest.messages`) and
nothing of any client, which is what lets ``arkitekt`` export it as its own.

The ``Task`` object itself looks nothing up, so it works the same in the loop, in
a worker thread and in code the action hands it to. The *ambient* task does not
reach a thread the action starts itself; pass ``task=`` to a call, or carry the
context, when you do that (see :mod:`rath.task`).
"""

import asyncio
import contextlib
import inspect
import json
import logging
import secrets
import time
from typing import TYPE_CHECKING, Any, ClassVar

from arkitekt_spec.actions import Execution, ReturnPortInput
from arkitekt_spec.declare.agents.errors import NoCallerError
from arkitekt_spec.declare.errors import (
    AgentLost,
    DismissedError,
    NotAWorkflowError,
    NotDeclaredError,
    StateChanged,
)
from arkitekt_spec.declare.live import Live
from arkitekt_spec.declare.task import (
    AssignmentHook,
    Decision,
    LocalTask,
    LogLevel,
    StateRef,
    TaskBlok,
    aretry,
    as_task_blok,
    retry,
)
from arkitekt_spec.declare.task import Task as TaskProtocol
from koil import check_cancelled, unkoil, unkoil_gen
from pydantic import JsonValue

from arkitekt_runtime.messages import EffectKind
from arkitekt_runtime.state.observable import config_of

if TYPE_CHECKING:
    from collections.abc import (
        AsyncGenerator,
        AsyncIterator,
        Callable,
        Generator,
        Iterator,
    )

    from arkitekt_spec.declare.structures.types import JSONSerializable
    from arkitekt_spec.declare.targets import CallTarget, ImplementationTarget
    from arkitekt_spec.declare.task import AssignPrompt, HookInput, StateRequirement

    from arkitekt_runtime.actors.helper import AssignmentHelper
    from arkitekt_runtime.invoke import AgentTarget
    from arkitekt_runtime.messages import Assign
    from arkitekt_runtime.postmans.types import Postman

logger = logging.getLogger("arkitekt.task")

_LOG_LEVELS = {
    LogLevel.DEBUG: logging.DEBUG,
    LogLevel.INFO: logging.INFO,
    LogLevel.WARN: logging.WARNING,
    LogLevel.ERROR: logging.ERROR,
    LogLevel.CRITICAL: logging.CRITICAL,
}


def _json(value: Any) -> Any:  # noqa: ANN401
    """``value``, if a recorded effect can carry it (JSON); else a clear TypeError."""
    try:
        json.dumps(value)
    except TypeError as e:
        raise TypeError(
            f"task.record(...) records JSON only; got {type(value).__name__}: {e}"
        ) from None
    return value


def _drawer_of(value: object) -> str:
    """The drawer a memory structure's reference names: outside its agent that is all a
    memory structure is."""
    drawer = value.get("object") if isinstance(value, dict) else value
    if not isinstance(drawer, str):
        raise TypeError(
            "task.collect takes what a call returned for a memory structure (its reference), "
            f"not {type(value).__name__}."
        )
    return drawer


def _recorded(decision: Decision) -> dict[str, Any]:
    """A decision as a workflow records it: a hold's without ``values``, as before asks had them."""
    return decision.model_dump(
        mode="json", exclude={"values"} if decision.values is None else None
    )


class Task:
    """One running assignment, as the action that runs it sees it."""

    __arkitekt_task__: ClassVar[bool] = True  # TASK_MARKER: injected, not a port

    def __init__(self, helper: "AssignmentHelper") -> None:
        self._helper = helper

    # -- what the task is ------------------------------------------------- #

    @property
    def assignment(self) -> "Assign":
        """The assignment this task runs."""
        return self._helper.assignment

    @property
    def id(self) -> str:
        """The task id."""
        return self._helper.task

    @property
    def user(self) -> str:
        """The user that caused the task."""
        return self._helper.user

    @property
    def assigner(self) -> str:
        """The user who assigned the task: the human at the root of its tree.

        The same for every task it delegated to, however deep, where :attr:`user` is
        whoever caused this hop. Who a task works *for*.
        """
        return self._helper.assigner

    @property
    def org(self) -> str:
        """The organization the task runs in, ``"<iss>#<org>"``."""
        return self._helper.org

    @property
    def token(self) -> str | None:
        """The provenance token; ``None`` when the implementation opted out."""
        return self._helper.token

    @property
    def traceparent(self) -> str | None:
        """Where in a trace the task was assigned (W3C ``traceparent``); ``None`` where nobody traces."""
        return self._helper.traceparent

    @property
    def agent(self) -> Any:  # noqa: ANN401 - ActorContext
        """The agent running this task's actor; ``None`` for a :meth:`local` task.

        A client's calls are parented through it -- child calls go over the
        agent's socket -- and a dependency proxy is made for it.
        """
        return self._helper.agent

    # -- reporting -------------------------------------------------------- #

    async def alog(self, message: str, level: LogLevel = LogLevel.DEBUG) -> None:
        """Log to the task."""
        await self._helper.alog(level, str(message))

    def log(self, message: str, level: LogLevel = LogLevel.DEBUG) -> None:
        """Log to the task."""
        unkoil(self.alog, message, level)

    async def aprogress(self, percentage: int, message: str | None = None) -> None:
        """Report progress, 0-100."""
        await self._helper.aprogress(int(percentage), message=message)

    def progress(self, percentage: int, message: str | None = None) -> None:
        """Report progress, 0-100."""
        unkoil(self.aprogress, percentage, message)

    async def apausepoint(self) -> None:
        """Pause here if the task was asked to."""
        await self._helper.abreakpoint()

    def pausepoint(self) -> None:
        """Pause here if the task was asked to."""
        unkoil(self.apausepoint)

    def check_cancelled(self) -> None:
        """Stop here if the task was cancelled: the cancellation point of a sync action."""
        check_cancelled()

    # -- effects ---------------------------------------------------------- #
    # Values the task takes from outside itself, each recorded as an ``EFFECT`` under a
    # key. A resumed workflow gets the recorded value back instead of taking a new one.

    async def anow(self) -> float:
        """The current time, in epoch seconds, recorded as this task's effect."""
        return await self._atake(EffectKind.NOW, time.time)

    def now(self) -> float:
        """The current time, in epoch seconds, recorded as this task's effect."""
        return unkoil(self.anow)

    async def arandom(self, n: int = 16) -> str:
        """``n`` random bytes, as hex, recorded as this task's effect."""
        return await self._atake(EffectKind.RANDOM, lambda: secrets.token_hex(n))

    def random(self, n: int = 16) -> str:
        """``n`` random bytes, as hex, recorded as this task's effect."""
        return unkoil(self.arandom, n)

    async def asleep(self, seconds: float) -> None:
        """Sleep for ``seconds``: the deadline is recorded, then slept until.

        A resumed workflow sleeps until the recorded deadline, so a sleep its agent died
        in only waits for what is left of it.
        """
        deadline = await self._atake(
            EffectKind.SLEEP, lambda: time.time() + max(0.0, seconds)
        )
        await asyncio.sleep(max(0.0, deadline - time.time()))

    def sleep(self, seconds: float) -> None:
        """Sleep for ``seconds``: the deadline is recorded, then slept until."""
        deadline = unkoil(
            self._atake, EffectKind.SLEEP, lambda: time.time() + max(0.0, seconds)
        )
        time.sleep(max(0.0, deadline - time.time()))

    async def arecord(self, fn: "Callable[[], Any]", key: str | None = None) -> Any:  # noqa: ANN401
        """Take a value from outside the task through ``fn`` (awaited if it is a coroutine
        function), recorded under ``key`` (by default ``RECORD:n``).

        A resumed workflow gets the recorded value back and does not call ``fn``: put
        anything that can differ from one run to the next here (an LLM completion, a
        search, a read of something another app may change). JSON only.
        """
        found, value, key = await self._helper.areplay(EffectKind.RECORD, key)
        if found:
            return value
        value = fn()
        if inspect.isawaitable(value):
            value = await value
        await self._helper.aeffect(EffectKind.RECORD, _json(value), key=key)
        return value

    def record(self, fn: "Callable[[], Any]", key: str | None = None) -> Any:  # noqa: ANN401
        """Take a value from outside the task through ``fn``, recorded (see :meth:`arecord`).

        ``fn`` runs here, in the calling thread, not in the event loop.
        """
        found, value, key = unkoil(self._helper.areplay, EffectKind.RECORD, key)
        if found:
            return value
        value = fn()
        unkoil(self._helper.aeffect, EffectKind.RECORD, _json(value), key)
        return value

    async def _atake(self, effect: EffectKind, take: "Callable[[], Any]") -> Any:  # noqa: ANN401
        found, value, key = await self._helper.areplay(effect)
        if found:
            return value
        value = take()
        await self._helper.aeffect(effect, value, key=key)
        return value

    # -- deciding about a lost step ---------------------------------------- #

    def retry(
        self,
        call: "Callable[..., Any]",
        *args: Any,
        attempts: int = 3,
        if_started: bool = False,
        **kwargs: Any,
    ) -> Any:  # noqa: ANN401
        """Call ``call(*args, **kwargs)``, again when its agent is lost and that is safe:
        the lost step never started, or ``if_started=True``. Anything else is re-raised."""
        return retry(call, *args, attempts=attempts, if_started=if_started, **kwargs)

    async def aretry(
        self,
        call: "Callable[..., Any]",
        *args: Any,
        attempts: int = 3,
        if_started: bool = False,
        **kwargs: Any,
    ) -> Any:  # noqa: ANN401
        """:meth:`retry`, awaiting ``call``."""
        return await aretry(
            call, *args, attempts=attempts, if_started=if_started, **kwargs
        )

    @contextlib.asynccontextmanager
    async def aguard(self, state: object, *paths: str) -> "AsyncIterator[None]":
        """Watch a dependency's state (the ``paths`` of it, or all of it) across a resume.

        The first run records the state's revision on entering. A resumed run, entering
        again, asks whether anything other than this workflow's own calls changed it since,
        or its agent restarted and set it up again: then it raises ``StateChanged`` instead
        of carrying on into a world that moved. Changes while the workflow runs are not
        watched.
        """
        await self._aenter_guard(state, paths)
        yield

    @contextlib.contextmanager
    def guard(self, state: object, *paths: str) -> "Iterator[None]":
        """Watch a dependency's state across a resume (see :meth:`aguard`)."""
        unkoil(self._aenter_guard, state, paths)
        yield

    @contextlib.contextmanager
    def qualified(self, *qualifiers: str) -> "Iterator[None]":
        """Say what the state changes made in the block are for.

        Every patch the task writes inside carries ``qualifiers``, added to those of an
        enclosing block. The names are the app's own::

            with task.qualified("homing"):
                state.position = 0
        """
        marks = self._helper.actor.task_mutation(self.assignment).marks
        if marks is None:
            yield
            return
        previous = marks.qualifiers
        marks.qualifiers = (*previous, *(q for q in qualifiers if q not in previous))
        try:
            yield
        finally:
            marks.qualifiers = previous

    @contextlib.contextmanager
    def updating(self, *states: object) -> "Iterator[None]":
        """Make everything the block changes on each of ``states`` one update of it::

            with task.updating(stage):
                stage.x = 10
                stage.y = 20

        Whoever follows the stage sees both or neither. Each state is held for the block
        (another task changing it waits), so keep it short and wait for nothing inside.
        """
        with contextlib.ExitStack() as held:
            for state in states:
                config = config_of(state)
                if config is not None:
                    held.enter_context(config.updating())
            yield

    async def acollect(self, *values: object) -> None:
        """Let go of memory structures this workflow's calls returned, before it ends.

        The agent that keeps them drops them: a call that still needs one fails. Nothing is
        waited for. A resumed workflow says it again, which changes nothing.
        """
        drawers = [_drawer_of(value) for value in values]
        postman, _, assignment = self._caller(calling=False)
        collect = getattr(postman, "acollect", None)
        if collect is None:
            raise NoCallerError(
                f"Task {self.id!r} runs where nothing can collect for it."
            )
        if drawers:
            await collect(parent=assignment.task, drawers=drawers)

    def collect(self, *values: object) -> None:
        """Let go of memory structures this workflow's calls returned (see :meth:`acollect`)."""
        unkoil(self.acollect, *values)

    async def _aenter_guard(self, state: object, paths: "tuple[str, ...]") -> None:
        if not isinstance(state, StateRef):
            raise TypeError(
                f"task.guard takes the state attribute of a dependency (task.guard(handler.plate)), "
                f"not {type(state).__name__}."
            )
        postman, _, assignment = self._caller(calling=False)
        ask = getattr(postman, "astate_revision", None)
        if ask is None:
            raise NoCallerError(
                f"Task {self.id!r} runs where nothing can answer a guard."
            )
        found, recorded, key = await self._helper.areplay(EffectKind.RECORD)
        if found:
            response = await ask(
                parent=assignment.task,
                dependency=state.dependency,
                state=state.state,
                since=recorded,
                paths=paths,
            )
            if response.changed:
                raise StateChanged(
                    response.detail
                    or f"{state.state!r} of {state.dependency!r} changed while the workflow was down."
                )
            return
        response = await ask(
            parent=assignment.task,
            dependency=state.dependency,
            state=state.state,
            paths=paths,
        )
        await self._helper.aeffect(EffectKind.RECORD, response.revision, key=key)

    async def ahold(
        self,
        message: str,
        *,
        prompt: "AssignPrompt | None" = None,
        lost: AgentLost | None = None,
    ) -> Decision:
        """Wait for a person to decide: the task is HELD with ``message`` (and ``prompt``)
        until someone approves or denies it, and returns their :class:`Decision`.

        A denial does not end the task: ``approved`` is False and it goes on. In a run in
        auto-mode the server approves at once (``auto``). ``lost`` puts what is known
        about a lost step in front of whoever decides: what running it again would do
        (its effects), how far it got. A resumed workflow gets the decision it already
        had back, without holding again: a denial stays a denial.
        """
        found, recorded, key = await self._helper.areplay(EffectKind.HOLD)
        if found:
            return Decision.model_validate(recorded)
        details = (
            {
                "started": lost.started,
                "last_progress": lost.last_progress,
                "effects": lost.effects,
                "task": lost.task,
            }
            if lost is not None
            else None
        )
        decision = await self._helper.ahold(message, details, prompt)
        await self._helper.aeffect(EffectKind.HOLD, _recorded(decision), key=key)
        return decision

    def hold(
        self,
        message: str,
        *,
        prompt: "AssignPrompt | None" = None,
        lost: AgentLost | None = None,
    ) -> Decision:
        """Wait for a person to decide (see :meth:`ahold`)."""
        return unkoil(self.ahold, message, prompt=prompt, lost=lost)

    async def _aask_declared(self, blok: TaskBlok, message: str) -> dict[str, Any]:
        """Hold on ``blok`` and return what was answered: an interactions protocol's proxy
        asks through here, ``blok`` naming its declared ask by key."""
        found, recorded, key = await self._helper.areplay(EffectKind.HOLD)
        if found:
            decision = Decision.model_validate(recorded)
        else:
            decision = await self._helper.ahold(message, None, None, blok)
            await self._helper.aeffect(EffectKind.HOLD, _recorded(decision), key=key)
        if not decision.approved:
            raise DismissedError(decision.answer, task=self.id)
        return dict(decision.values or {})

    async def adynamic_ask(
        self,
        blok: "TaskBlok | str",
        *,
        args: dict[str, JsonValue] | None = None,
        returns: list[ReturnPortInput] | None = None,
    ) -> dict[str, Any]:
        """Ask a person through a blok made now: the task is HELD on ``blok`` (a
        :class:`TaskBlok`, or BSX source) until they answer in it.

        Only an action declaring ``dynamic_asks`` may: one asking what it knows up front
        declares an interactions protocol instead (``@app.interactions``), typed. The blok is the prompt;
        its ``name`` is what the ask is listed as. Returns what the blok answered
        (``task.answer(values: {...})``), checked by the server against its ``returns``;
        a structure comes as ``{"__identifier", "object"}``. Raises :class:`DismissedError`
        when it is dismissed, and :class:`BlokRefused` when the server cannot make the blok
        or refuses the ask. A resumed workflow gets the answer it already had back.

        Raises:
            NotDeclaredError: If the action does not declare ``dynamic_asks``.
        """
        if not self._helper.dynamic_asks:
            raise NotDeclaredError(
                f"Task {self.id!r} asked through a blok made at ask time, which only an action "
                "declaring dynamic_asks=True may: declare it with @ask on an interactions "
                "protocol (@app.interactions) instead, or set dynamic_asks."
            )
        task_blok = as_task_blok(blok, args=args, returns=returns)
        return await self._aask_declared(task_blok, task_blok.name or "")

    def dynamic_ask(
        self,
        blok: "TaskBlok | str",
        *,
        args: dict[str, JsonValue] | None = None,
        returns: list[ReturnPortInput] | None = None,
    ) -> dict[str, Any]:
        """Ask a person through a blok made now (see :meth:`adynamic_ask`)."""
        return unkoil(self.adynamic_ask, blok, args=args, returns=returns)

    async def _ainform_declared(self, blok: TaskBlok, message: str) -> None:
        """Show ``blok`` while the task goes on: an interactions protocol's proxy informs
        through here, ``blok`` naming its declared inform by key."""
        await self._helper.ainform(blok, message)

    async def adynamic_inform(
        self, blok: "TaskBlok | str", *, args: dict[str, JsonValue] | None = None
    ) -> None:
        """Show a person a blok made now (a :class:`TaskBlok`, or BSX source) while the task
        goes on: a chart of its progress, a result. Nothing waits; a blok the server cannot
        make is logged, never raised.

        Only an action declaring ``dynamic_informs`` may: one showing what it knows up front
        declares it with ``@inform`` on an interactions protocol instead
        (``@app.interactions``), typed. The blok's ``name`` is what the inform is listed as.

        Raises:
            NotDeclaredError: If the action does not declare ``dynamic_informs``.
            ValueError: If ``blok`` names a declared inform by key, which only its proxy shows.
        """
        task_blok = self._dynamic_inform_blok(blok, args)
        await self._helper.ainform(task_blok, task_blok.name)

    def dynamic_inform(
        self, blok: "TaskBlok | str", *, args: dict[str, JsonValue] | None = None
    ) -> None:
        """Show a person a blok made now while the task goes on (see :meth:`adynamic_inform`)."""
        return unkoil(self.adynamic_inform, blok, args=args)

    def dynamic_live(
        self, blok: "TaskBlok | str", *, args: dict[str, JsonValue] | None = None
    ) -> Live:
        """Show a person a blok made now for a ``with`` (or ``async with``) block that changes it::

            async with task.dynamic_live(source, args={"done": 0}) as live:
                await live.aupdate(done=3)    # the same tree, other args
                await live.aredraw(better)    # another tree

        Args are JSON: nothing declares them, so nothing converts them. Raises as
        :meth:`adynamic_inform` does.
        """
        from arkitekt_runtime.actors.live import TaskLive

        task_blok = self._dynamic_inform_blok(blok, args)

        async def opened() -> TaskBlok:
            return task_blok

        async def as_json(changes: dict[str, Any]) -> dict[str, Any]:
            return changes

        return TaskLive(self._helper, opened, as_json, task_blok.name)

    def _dynamic_inform_blok(
        self, blok: "TaskBlok | str", args: dict[str, JsonValue] | None
    ) -> TaskBlok:
        """``blok`` as a task may show it without having declared it."""
        if not self._helper.dynamic_informs:
            raise NotDeclaredError(
                f"Task {self.id!r} showed a blok made at inform time, which only an action "
                "declaring dynamic_informs=True may: declare it with @inform on an interactions "
                "protocol (@app.interactions) instead, or set dynamic_informs."
            )
        task_blok = as_task_blok(blok, args=args)
        if task_blok.key is not None:
            raise ValueError(
                f"Task {self.id!r} showed the declared inform {task_blok.key!r} by key: call it on "
                "the interactions protocol the action is handed instead."
            )
        return task_blok

    # -- calling ---------------------------------------------------------- #

    def _caller(self, calling: bool = True) -> "tuple[Postman, Any, Assign]":
        """The socket, the run and the parent for a call made as this task's child.

        Read off the assignment rather than looked up: the postman is the agent's
        caller socket, the parent is this task's own assignment, and the run (the
        agent's ``bound_app``) is what the call's references expand through. Mirrors
        :meth:`rekuest.actors.dependency.AgentMethodProxy._call_kwargs`, whose docstring
        puts it best -- nothing is looked up from context.

        ``calling`` is False for what reads through the socket without calling (a guard):
        only a call made to an action found at run time needs ``dynamic_calls``.

        Raises:
            NotDeclaredError: If it is a call and the workflow does not declare
                ``dynamic_calls``.
            NoCallerError: If no agent runs this task: a child call needs a socket to
                leave over and an assignment to hang off.
        """
        agent = self._helper.agent
        assignment = self._helper.assignment
        if (
            calling
            and self._helper.execution == Execution.WORKFLOW
            and not self._helper.dynamic_calls
        ):
            raise NotDeclaredError(
                f"Task {self.id!r} called an action it found at run time, which only a workflow "
                "declaring dynamic_calls=True may: call it through a dependency (a parameter "
                "annotated with an @app.declare protocol) instead, or set dynamic_calls."
            )
        if self._helper.execution != Execution.WORKFLOW:
            raise NotAWorkflowError(
                f"Task {self.id!r} called another action, which only a workflow may do: "
                "register it with @app.workflow. A workflow finds the calls it made again "
                "when it is resumed; a plain action cannot."
            )
        if agent is None or assignment is None:
            raise NoCallerError(
                f"Task {self.id!r} runs for no assignment, so a call made through it "
                "would have nothing to be a child of. Call through a Rekuest client "
                "instead -- rekuest.call(action, ...) -- which makes a root."
            )
        return agent.caller_postman, getattr(agent, "bound_app", None), assignment

    async def acall(
        self,
        target: "CallTarget | ImplementationTarget",
        *args: Any,
        reference: str | None = None,
        hooks: "list[HookInput] | None" = None,
        capture: bool = False,
        ephemeral: bool = False,
        escalate_to_interrupt: bool = False,
        cancel_timeout: float | None = None,
        call_key: str | None = None,
        prompt: "AssignPrompt | None" = None,
        state_requires: "list[StateRequirement] | None" = None,
        on_lost: str | None = None,
        max_resumes: int | None = None,
        inquire_after: float | None = None,
        balance: str | None = None,
        on_agent: "AgentTarget | None" = None,
        **kwargs: Any,
    ) -> Any:  # noqa: ANN401 -- whatever the action returns
        """Call an action as a child of this task::

            action = await rekuest.aresolve(action_id)  # rekuest: Rekuest, a parameter
            await task.acall(action, x=21)

        For an action found at run time, in a workflow with ``dynamic_calls=True``. An action
        you know beforehand is better declared as a dependency. Unless the run is in
        auto-mode, a person approves the call before it runs.

        Args:
            target: A fetched action or implementation. A task cannot look one up by id.
            *args: The action's arguments, in the order it declares them.
            reference: Your own name for this call. The same call under the same name finds
                the first task instead of starting another. Made up when left out.
            hooks: Actions the server starts along with the task.
            capture: Put what the action prints into the task's log. Its agent starts no
                other task meanwhile.
            ephemeral: For previews: the server drops the child, and what it called, a while
                after the run ended (a day by default). A structure it returned keeps its
                record, other data it made does not.
            escalate_to_interrupt: When cancelled, interrupt the task if it has not ended
                within ``cancel_timeout``.
            cancel_timeout: Seconds a cancelled call waits for its task to end (5 by default).
            call_key: Tells apart concurrent calls to the same target with the same
                arguments: a resumed workflow finds its calls again by it. Derived from the
                target, the arguments and the count when left out.
            prompt: Why, in your words, for the person who approves the call.
            state_requires: What the agent's state must hold. The agent checks it right
                before running; if it does not hold, nothing runs.
            on_lost: If the agent dies while the task runs: ``"FAIL"`` ends it lost,
                ``"RESUME"`` lets a workflow go on, ``"RESTART"`` runs anything else again
                from the start. By default a workflow resumes and anything else ends lost.
            max_resumes: How often it may be sent again after that (3 by default).
            inquire_after: Seconds of silence after which the agent is asked whether it is
                still on it (30 by default). ``0`` never asks.
            balance: Which agent runs it when several could: ``"LEAST_BUSY"`` (the default)
                the one with the fewest open tasks, ``"ROUND_ROBIN"`` each in turn, or
                ``"RANDOM"``. With ``on_agent`` there is nothing to choose.
            on_agent: The agent to run on: its id, or a fetched agent. By default
                ``balance`` picks one. An action that uses its agent's state needs it; an implementation
                already names its agent, and refuses it.
            **kwargs: The action's arguments, by name.

        Raises:
            ErrorCallError: The action raised an error.
            CriticalCallError: It ended badly, or somebody cancelled it.
            AgentLost: Its agent died; whether it finished is unknown.
            StatePreconditionFailed: ``state_requires`` did not hold; nothing ran.
            StatefulNeedsAgent: The action needs ``on_agent``.
            DeniedError: A person refused the call; nothing ran.
            NotAWorkflowError: This task is a plain action's, which may not call.
            NotDeclaredError: The workflow does not set ``dynamic_calls=True``.
        """
        from arkitekt_runtime.invoke import _acall

        postman, origin, parent = self._caller()
        return await _acall(
            target,
            *args,
            postman=postman,
            origin=origin,
            parent=parent,
            reference=reference,
            hooks=hooks,
            capture=capture,
            ephemeral=ephemeral,
            escalate_to_interrupt=escalate_to_interrupt,
            cancel_timeout=cancel_timeout,
            call_key=call_key,
            prompt=prompt,
            state_requires=state_requires,
            on_lost=on_lost,
            max_resumes=max_resumes,
            inquire_after=inquire_after,
            balance=balance,
            on_agent=on_agent,
            **kwargs,
        )

    def call(
        self,
        target: "CallTarget | ImplementationTarget",
        *args: Any,
        on_agent: "AgentTarget | None" = None,
        **kwargs: Any,
    ) -> Any:  # noqa: ANN401 -- whatever the action returns
        """Call an action as a child of this task and wait for its result::

            task.call(action, x=21)

        Takes every option of :meth:`acall` as a keyword.
        """
        self._caller()  # refuse a local task here, not inside koil's loop machinery
        return unkoil(self.acall, target, *args, on_agent=on_agent, **kwargs)

    async def aiterate(
        self,
        target: "CallTarget | ImplementationTarget",
        *args: Any,
        reference: str | None = None,
        hooks: "list[HookInput] | None" = None,
        capture: bool = False,
        ephemeral: bool = False,
        escalate_to_interrupt: bool = False,
        cancel_timeout: float | None = None,
        call_key: str | None = None,
        prompt: "AssignPrompt | None" = None,
        state_requires: "list[StateRequirement] | None" = None,
        on_lost: str | None = None,
        max_resumes: int | None = None,
        inquire_after: float | None = None,
        balance: str | None = None,
        on_agent: "AgentTarget | None" = None,
        **kwargs: Any,
    ) -> "AsyncGenerator[Any, None]":
        """Stream what a generator action yields, as a child of this task::

            async for step in task.aiterate(action, to=3):
                ...

        Takes the options of :meth:`acall`.
        """
        from arkitekt_runtime.invoke import _aiterate

        postman, origin, parent = self._caller()
        async for value in _aiterate(
            target,
            *args,
            postman=postman,
            origin=origin,
            parent=parent,
            reference=reference,
            hooks=hooks,
            capture=capture,
            ephemeral=ephemeral,
            escalate_to_interrupt=escalate_to_interrupt,
            cancel_timeout=cancel_timeout,
            call_key=call_key,
            prompt=prompt,
            state_requires=state_requires,
            on_lost=on_lost,
            max_resumes=max_resumes,
            inquire_after=inquire_after,
            balance=balance,
            on_agent=on_agent,
            **kwargs,
        ):
            yield value

    def iterate(
        self,
        target: "CallTarget | ImplementationTarget",
        *args: Any,
        on_agent: "AgentTarget | None" = None,
        **kwargs: Any,
    ) -> "Generator[Any, None, None]":
        """Stream a generator action's yields, blocking between them (``on_agent`` as in :meth:`acall`)."""
        self._caller()  # refuse a local task here, not inside koil's loop machinery
        return unkoil_gen(self.aiterate, target, *args, on_agent=on_agent, **kwargs)

    async def acall_raw(
        self,
        kwargs: "dict[str, JSONSerializable] | None" = None,
        *,
        action: "CallTarget | None" = None,
        implementation: "ImplementationTarget | None" = None,
        reference: str | None = None,
        hooks: "list[HookInput] | None" = None,
        capture: bool = False,
        ephemeral: bool = False,
        escalate_to_interrupt: bool = False,
        cancel_timeout: float | None = None,
        call_key: str | None = None,
        prompt: "AssignPrompt | None" = None,
        state_requires: "list[StateRequirement] | None" = None,
        on_lost: str | None = None,
        max_resumes: int | None = None,
        inquire_after: float | None = None,
        balance: str | None = None,
        on_agent: "AgentTarget | None" = None,
    ) -> Any:  # noqa: ANN401 -- the raw backend payload
        """Call with already-serialized arguments, as a child of this task.

        ``on_agent`` goes with ``action``: this action, on that agent (see :meth:`acall`).
        """
        from arkitekt_runtime.invoke import _acall_raw

        postman, _, parent = self._caller()
        return await _acall_raw(
            postman=postman,
            kwargs=kwargs,
            action_id=action.id if action is not None else None,
            implementation_id=implementation.id if implementation is not None else None,
            parent=parent,
            reference=reference,
            hooks=hooks,
            capture=capture,
            ephemeral=ephemeral,
            escalate_to_interrupt=escalate_to_interrupt,
            cancel_timeout=cancel_timeout,
            call_key=call_key,
            prompt=prompt,
            state_requires=state_requires,
            on_lost=on_lost,
            max_resumes=max_resumes,
            inquire_after=inquire_after,
            balance=balance,
            on_agent=on_agent,
        )

    async def acall_dependency_raw(
        self,
        dependency: str,
        method: str,
        kwargs: "dict[str, JSONSerializable] | None" = None,
        *,
        reference: str | None = None,
        call_key: str | None = None,
    ) -> Any:  # noqa: ANN401 -- the raw backend payload
        """Call a method of a dependency bound to this task, with already-serialized arguments.

        For a caller that learns its dependencies when it runs (a flow engine, whose steps
        the flow names): an action that declares its dependencies takes them as parameters
        instead. The call goes to the agent the dependency was bound to when this task was
        assigned, so it needs no ``dynamic_calls``.
        """
        from arkitekt_runtime.calls import acall_dependency_raw

        postman, _, parent = self._caller(calling=False)
        return await acall_dependency_raw(
            dependency,
            method,
            kwargs or {},
            postman=postman,
            parent=parent,
            reference=reference,
            call_key=call_key,
        )

    async def aiterate_dependency_raw(
        self,
        dependency: str,
        method: str,
        kwargs: "dict[str, JSONSerializable] | None" = None,
        *,
        reference: str | None = None,
        call_key: str | None = None,
    ) -> "AsyncGenerator[Any, None]":
        """Stream a generator method of a dependency bound to this task, each yield raw.

        The streaming counterpart of :meth:`acall_dependency_raw`.
        """
        from arkitekt_runtime.calls import aiterate_dependency_raw

        postman, _, parent = self._caller(calling=False)
        async for value in aiterate_dependency_raw(
            dependency,
            method,
            kwargs or {},
            postman=postman,
            parent=parent,
            reference=reference,
            call_key=call_key,
        ):
            yield value

    async def aiterate_raw(
        self,
        kwargs: "dict[str, JSONSerializable] | None" = None,
        *,
        action: "CallTarget | None" = None,
        implementation: "ImplementationTarget | None" = None,
        reference: str | None = None,
        hooks: "list[HookInput] | None" = None,
        capture: bool = False,
        ephemeral: bool = False,
        escalate_to_interrupt: bool = False,
        cancel_timeout: float | None = None,
        call_key: str | None = None,
        prompt: "AssignPrompt | None" = None,
        state_requires: "list[StateRequirement] | None" = None,
        on_lost: str | None = None,
        max_resumes: int | None = None,
        inquire_after: float | None = None,
        balance: str | None = None,
        on_agent: "AgentTarget | None" = None,
    ) -> "AsyncGenerator[Any, None]":
        """Stream with already-serialized arguments, as a child of this task (``on_agent`` as in :meth:`acall_raw`)."""
        from arkitekt_runtime.invoke import _aiterate_raw

        postman, _, parent = self._caller()
        async for value in _aiterate_raw(
            postman=postman,
            kwargs=kwargs,
            action_id=action.id if action is not None else None,
            implementation_id=implementation.id if implementation is not None else None,
            parent=parent,
            reference=reference,
            hooks=hooks,
            capture=capture,
            ephemeral=ephemeral,
            escalate_to_interrupt=escalate_to_interrupt,
            cancel_timeout=cancel_timeout,
            call_key=call_key,
            prompt=prompt,
            state_requires=state_requires,
            on_lost=on_lost,
            max_resumes=max_resumes,
            inquire_after=inquire_after,
            balance=balance,
            on_agent=on_agent,
        ):
            yield value

    def install_hook(self, hook: "AssignmentHook") -> None:
        """Install an assignment hook for this task."""
        self._helper.install_hook(hook)

    @classmethod
    def local(
        cls, id: str = "local", user: str = "local", org: str = "local"
    ) -> LocalTask:
        """A task for calling an action directly, with no agent behind it.

        The spec's :class:`~arkitekt_spec.declare.task.LocalTask`: logs and progress go
        to the ``arkitekt.task`` logger, pause points return at once, and calls raise
        :class:`~arkitekt_spec.declare.agents.errors.NoCallerError`.
        """
        return LocalTask(id=id, user=user, org=org)


if TYPE_CHECKING:  # the type checker proves the running task is the spec's Task

    def _running_task_is_a_task(task: Task) -> TaskProtocol:
        return task


__all__ = ["Task"]
