"""Base agent class

This is the base class for all agents. It provides the basic functionality
for managing the lifecycle of the actors that are spawned from it.

"""

import asyncio
import contextlib
import copy
import dataclasses
import hashlib
import json
import logging
import threading
import time
import uuid
import warnings
from collections.abc import (
    AsyncGenerator,
    AsyncIterator,
    Awaitable,
    Coroutine,
    Iterator,
    Sequence,
)
from types import TracebackType
from typing import (
    TYPE_CHECKING,
    Any,
    ClassVar,
    TypeVar,
)

import janus
import jsonpatch  # type: ignore[import-untyped]
from arkitekt_spec.actions import StateDefinitionInput
from arkitekt_spec.declare.agents.connection import (
    ConnectionListener,
    ConnectionState,
    TaskEvent,
    TaskEventKind,
    TaskListener,
)
from arkitekt_spec.declare.agents.errors import (
    AgentException,
    NoCallerError,
    ProvisionException,
)
from arkitekt_spec.declare.agents.hooks.registry import (
    ShutdownHook,
    StartupHook,
    StartupHookReturns,
)
from arkitekt_spec.declare.agents.types import AppContext, BoundApp, T
from arkitekt_spec.declare.app import AppRegistry
from arkitekt_spec.declare.catalogs import CatalogWarning
from arkitekt_spec.declare.errors import ObjectGone
from arkitekt_spec.declare.protocol.types import AnyState
from arkitekt_spec.declare.state.publish import SHUTDOWN, Patch
from arkitekt_spec.declare.structures.registry import StructureRegistry
from arkitekt_spec.declare.structures.types import JSONSerializable
from arkitekt_spec.scalars import Identifier
from koil.composition import KoiledModel
from pydantic import ConfigDict, Field, PrivateAttr

from arkitekt_runtime import messages
from arkitekt_runtime.actors.build import actor_builder_for
from arkitekt_runtime.actors.types import Actor
from arkitekt_runtime.agents.backend import AgentBackend, LocalAgentBackend
from arkitekt_runtime.agents.dataclasses import (
    QueuedAssign,
    QueuedMessage,
    QueuedRead,
    QueuedStep,
    QueuedUpdate,
    RevisedState,
)
from arkitekt_runtime.agents.drawers import Drawer, check_limit, size_of
from arkitekt_runtime.agents.hardware import detect_hardware
from arkitekt_runtime.agents.hooks.materialize import materialize_hook
from arkitekt_runtime.agents.journal import (
    Journal,
    JournalEntry,
    TaskClosedError,
    TaskGate,
    is_probe_task,
    task_of,
)
from arkitekt_runtime.agents.lock import TaskLock
from arkitekt_runtime.agents.policy import ConnectionPolicy
from arkitekt_runtime.agents.transport.types import AgentTransport, HandshakeParams
from arkitekt_runtime.locks import LockRefused
from arkitekt_runtime.postmans.types import ReplaysCalls
from arkitekt_runtime.state.expand import aexpand_state
from arkitekt_runtime.state.observable import (
    Mutation,
    adopt,
    config_of,
    evented,
    let_go,
    report_again,
    settle,
)
from arkitekt_runtime.state.readonly import read_only_view
from arkitekt_runtime.state.shrink import ashrink_state
from arkitekt_runtime.state.write import write_view
from arkitekt_runtime.structures.serialization.actor import ashrink_return
from arkitekt_runtime.task_scope import current_task_id, task_id_scope

logger = logging.getLogger(__name__)


def _as_sent(value: Any) -> Any:  # noqa: ANN401
    """A shrunk value as whoever is sent it has it: a copy, its keys strings."""
    if isinstance(value, dict):
        return {str(key): _as_sent(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_as_sent(item) for item in value]
    return value


#: How long expanding one persisted state may take (its structures may hit a server).
PREVIOUS_STATE_TIMEOUT = 10.0

# How many finished task ids an agent remembers: to recognise an Assign for work that
# already ran, and to answer ``ENDED`` rather than ``UNKNOWN`` when asked about it.
_FINISHED_TASKS_REMEMBERED = 2048

#: What the agent's ordered queue carries.
QueuedItem = QueuedUpdate | QueuedMessage | QueuedAssign | QueuedStep | QueuedRead

# ``AppContext``/``RevisedState``/``QueuedUpdate`` used to be defined here;
# they stay importable from this module.
__all__ = [
    "BaseAgent",
    "NoCallerError",
    "AppContext",
    "T",
    "QueuedUpdate",
    "RevisedState",
]


if TYPE_CHECKING:
    from types import TracebackType

    from arkitekt_spec.declare.task import AssignPrompt, HookInput, StateRequirement

    from arkitekt_runtime.postmans.types import Postman, TaskEventLike
    from arkitekt_runtime.types import TaskPolicy


NO_CALLER_MESSAGE = (
    "This runtime cannot call other actions: no caller is wired into its agent. Run the "
    "app in distributed mode (rekuest) to call actions of other apps."
)


_NoCallerPostmanT = TypeVar("_NoCallerPostmanT", bound="NoCallerPostman")


class NoCallerPostman:
    """The caller of an agent that cannot call other actions: every call fails at once.

    A postman rather than a raising property, so that reading ``caller_postman`` never
    fails; only calling through it does. (On Python 3.11 an ``isinstance`` check against
    a runtime-checkable protocol reads every member, so a raising property made the
    check itself raise.)
    """

    @property
    def connected(self) -> bool:
        """Never: there is nothing to originate work through."""
        return False

    async def aassign(
        self,
        *,
        args: dict[str, Any],
        capture: bool = False,
        reference: str | None = None,
        hooks: "Sequence[HookInput] | None" = None,
        action: str | None = None,
        implementation: str | None = None,
        agent: str | None = None,
        parent: str | None = None,
        dependency: str | None = None,
        method: str | None = None,
        escalate_to_interrupt: bool = False,
        cancel_timeout: float | None = None,
        call_key: str | None = None,
        prompt: "AssignPrompt | None" = None,
        policy: "TaskPolicy | None" = None,
        state_requires: "list[StateRequirement] | None" = None,
        on_lost: str | None = None,
        max_resumes: int | None = None,
        inquire_after: float | None = None,
    ) -> "AsyncGenerator[TaskEventLike, None]":
        """Refuse the call.

        Raises:
            NoCallerError: Always.
        """
        raise NoCallerError(NO_CALLER_MESSAGE)
        yield  # an async generator, like every postman's aassign

    async def __aenter__(self: _NoCallerPostmanT) -> _NoCallerPostmanT:
        """Nothing to connect."""
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: "TracebackType | None",
    ) -> None:
        """Nothing to release."""


@dataclasses.dataclass
class _Reported:
    """What a task under way last said of itself."""

    status: "messages.TaskStatus" = messages.TaskStatus.RUNNING
    at: float = 0.0
    progress: int | None = None
    message: str | None = None


_BaseAgentT = TypeVar("_BaseAgentT", bound="BaseAgent")


class BaseAgent(KoiledModel):
    """Agent

    Agents are the governing entities for every app. They are responsible for
    managing the lifecycle of the direct actors that are spawned from them through arkitekt.

    Agents are nothing else than actors in the classic distributed actor model, but they are
    always provided when the app starts and they do not provide functionality themselves but rather
    manage the lifecycle of the actors that are spawned from them.

    The actors that are spawned from them are called guardian actors and they are the ones that+
    provide the functionality of the app. These actors can then in turn spawn other actors that
    are not guardian actors. These actors are called non-guardian actors and their lifecycle is
    managed by the guardian actors that spawned them. This allows for a hierarchical structure
    of actors that can be spawned from the agents.


    """

    name: str | None = Field(
        default=None,
        description="The name of the agent. This is used to identify the agent in the system.",
    )
    description: str | None = Field(
        default=None,
        description=(
            "What this agent is, in a sentence, shown beside its name in the UI. "
            "Omitting it leaves whatever the agent already has -- unlike the name, "
            "which the backend falls back to the client id for."
        ),
    )
    supervisor: str | None = Field(
        default=None,
        description=(
            "The app that says it controls this agent's lifecycle, e.g. the engine that "
            "started its container. A hint, never authority; not part of the hash."
        ),
    )

    shelve: dict[str, Any] = Field(default_factory=dict)
    """Values this agent shelved locally, by drawer. Owned by this agent only and
    emptied whenever it tears down."""
    transport: AgentTransport
    task_scopes: list[Any] = Field(
        default_factory=list,
        description="Context-manager factories entered around every assignment, handed its task (see arkitekt_runtime.task_scope). rekuest's agent enters rath's, so service clients attribute their requests.",
    )
    backend: AgentBackend = Field(
        default_factory=LocalAgentBackend,
        description="Where this agent registers itself, mints sessions and shelves values. Off the message socket; see rekuest.agents.backend.",
    )
    app_registry: AppRegistry = Field(default_factory=AppRegistry)
    bound_app: BoundApp | None = Field(
        default=None,
        exclude=True,
        description="The running app this agent belongs to: it answers get(cls) with the app's clients (arkitekt's Runtime), which are injected into parameters annotated with a client class. None for an agent that runs on its own.",
    )

    connection_listener: ConnectionListener | None = Field(
        default=None,
        exclude=True,
        description="Told when the backend acknowledges the agent and when the link drops (see arkitekt_spec.declare.agents.connection). Settable per run, like force; None reports to nobody.",
    )

    task_listener: TaskListener | None = Field(
        default=None,
        exclude=True,
        description="Told what happens to each task this agent runs: assigned (with its arguments), progress, yielded, done, failed, cancelled. Settable per run; None reports to nobody.",
    )

    contexts: dict[str, Any] = Field(
        default_factory=dict,
        description="Maps context keys to context values registed with @context",
    )
    states: dict[str, AnyState] = Field(
        default_factory=dict,
        description="Maps the state key to the state value. This is used to store the states of the agent.",
    )
    locks: dict[str, TaskLock] = Field(default_factory=dict)

    capture_condition: asyncio.Condition = Field(default_factory=asyncio.Condition)
    capture_active: bool = Field(default=False)

    managed_actors: dict[str, Actor] = Field(default_factory=dict)

    managed_assignments: dict[str, messages.Assign] = Field(default_factory=dict)
    running_assignments: dict[str, str] = Field(
        default_factory=dict, description="Maps task to actor id"
    )

    _current_shrunk_states: dict[str, JSONSerializable] = PrivateAttr(
        default_factory=lambda: {}  # type: ignore[return-value]
    )
    _stale_fields: set[tuple[str, str]] = PrivateAttr(default_factory=set)
    """Fields of states (by interface and name) of which a change could not be reported:
    what follows is only told of them again as a whole."""
    _held_updates: list[QueuedUpdate] | None = PrivateAttr(default=None)
    """Updates made while the states' baseline is on its way; None when it is not."""
    _held_updates_lock: threading.Lock = PrivateAttr(default_factory=threading.Lock)
    _app_context: AppContext | None = PrivateAttr(default=None)
    _caller_postman: "Postman | None" = PrivateAttr(default=None)
    """What calls to other actions go through, when the runtime wires one in."""

    _connected_event: asyncio.Event = PrivateAttr(default_factory=asyncio.Event)
    # What the backend said it reads beyond the base protocol, on the last Init.
    _backend_features: frozenset[str] = PrivateAttr(default_factory=frozenset)
    _lock_requests: "dict[str, asyncio.Future[str | None]]" = PrivateAttr(
        default_factory=lambda: {}  # type: ignore[return-value]
    )
    """What tasks wait for of others' locks, by request; the answer is why not, or ``None``."""
    _loans: "dict[tuple[str, str], tuple[bool, asyncio.Task[None]]]" = PrivateAttr(
        default_factory=lambda: {}  # type: ignore[return-value]
    )
    """What is under way of giving a lock to a task of another agent (``True``), or having it back."""
    _kept_lent: bool = PrivateAttr(default=False)
    _warned_no_pose: bool = PrivateAttr(default=False)
    """Set when the server acknowledges the agent (an ``Init`` message is received)."""
    _receiver: AsyncIterator[messages.ToAgentMessage] | None = PrivateAttr(default=None)
    """The live transport message stream, shared between ``aconnect`` and ``aloop``."""
    _consume_task: asyncio.Task[None] | None = PrivateAttr(default=None)
    """The task consuming ``_receiver``: started by ``aconnect`` (the activation that
    follows ``Init`` needs socket replies), adopted by ``aloop``, stopped by teardown."""
    _provider_ready: bool = PrivateAttr(default=True)
    """Whether work the backend assigns can run. False between the socket opening and
    the end of activation: the backend may dispatch as soon as it has sent ``Init``, but
    the states and contexts an actor needs exist only once activation is through."""
    _held_provider_messages: list[messages.ToAgentMessage] = PrivateAttr(
        default_factory=list
    )
    """Provider messages that arrived before activation, replayed in order after it."""

    _interface_stateschema_input_map: dict[str, StateDefinitionInput] = PrivateAttr(
        default_factory=lambda: {}  # typ
    )

    _disconnect_watchdog_task: asyncio.Task[None] | None = PrivateAttr(default=None)
    _background_tasks: dict[str, asyncio.Task[None]] = PrivateAttr(
        default_factory=lambda: {}
    )
    _collected_state_schemas: dict[str, StateDefinitionInput] = PrivateAttr(
        default_factory=lambda: {}
    )
    _collected_startup_hooks: dict[str, StartupHook] = PrivateAttr(
        default_factory=lambda: {}
    )
    _collected_shutdown_hooks: dict[str, ShutdownHook] = PrivateAttr(
        default_factory=lambda: {}
    )
    _collected_background_workers: dict[str, Any] = PrivateAttr(
        default_factory=lambda: {}
    )
    _ran_startup_hooks: bool = PrivateAttr(default=False)
    _patch_lifecycle: str | None = PrivateAttr(default=None)
    """What a patch made outside any task says of when it was made (``SHUTDOWN``), if anything."""
    _entered_lifecycles: list[Any] = PrivateAttr(default_factory=list)
    """The lifecycle hooks started in this run, in order: what follows their yield is owed."""
    # A stopped run reaches teardown from several places (the loop, leaving the
    # agent); it runs once per connect.
    _torn_down: bool = PrivateAttr(default=False)
    _actor_builders: dict[str, Any] = PrivateAttr(default_factory=dict)
    """Built once per interface, from the registry's declarations (actors.build)."""
    """Set once the startup hooks have run, so teardown only runs the shutdown hooks
    for an agent that actually started (and only once per start)."""

    # Event based necessities
    force: bool | None = Field(
        default=None,
        description="Kick any connection already registered for this agent and take over. None defers to the transport's own build-time policy.",
    )
    current_session: str = Field(
        default_factory=lambda: str(uuid.uuid4()),
        description="A unique identifier for the current session. This is used to group patches and snapshots that belong to the same logical session together. By default an agent start a new session when booting up",
    )
    _event_queue: janus.Queue[QueuedItem] | None = PrivateAttr(default=None)
    """The agent's one ordered path: state patches, task reports, lock changes and the
    session baseline are numbered and handed to the transport from here, in the
    order they were made (see ``docs/journal.md``)."""
    _patch_processor_task: asyncio.Task[None] | None = PrivateAttr(default=None)
    _journal: Journal = PrivateAttr(default_factory=Journal)
    _task_gates: dict[str, TaskGate] = PrivateAttr(default_factory=dict)
    """Per task: once its end is reported, its reports and state changes are refused."""
    _drawers: dict[str, Drawer] = PrivateAttr(default_factory=dict)
    """What is known of each shelved value, by its resource id."""
    _shelve_lock: threading.Lock = PrivateAttr(default_factory=threading.Lock)
    """Worker threads shelve too: a value and its drawer come and go together, and two
    values cannot both take the last room under the ``memory_limit``."""
    _dispatch_tasks: set["asyncio.Task[None]"] = PrivateAttr(default_factory=set)
    """Reports dispatched from synchronous code that could not be queued."""
    stamps_frames: ClassVar[bool] = True
    """Whether numbered frames carry ``pos``/``journal_session``/``agent_ts``/``task_step``
    on the wire. The served agent adds them only for websocket clients that opt in."""
    # Recently finished task ids (insertion-ordered, bounded): lets a redelivered Assign for
    # work that already ran be recognised after ``managed_assignments`` has forgotten it.
    _finished_tasks: dict[str, None] = PrivateAttr(default_factory=dict)
    _task_reports: dict[str, "_Reported"] = PrivateAttr(default_factory=dict)
    """Per task under way: where it stands and what it last said, for whoever asks about it."""
    global_revision: int = 0
    snapshot_interval: int = Field(
        default=60,
        description="How many persisted patches should elapse before all current shrunk states are checkpointed.",
    )
    teardown_join_timeout: float = Field(
        default=5.0,
        description="Maximum seconds to wait for queued state patches to flush during teardown before closing the patch queue anyway. Bounds teardown so it can never hang on an unconsumed patch.",
    )
    actor_cancel_timeout: float = Field(
        default=5.0,
        description="Maximum seconds to wait for one actor to cancel its in-flight assignments during teardown before abandoning it. Bounds teardown so an actor that swallows cancellation cannot hang it.",
    )
    cancel_grace_period: float = Field(
        default=5.0,
        description="Maximum seconds to wait for the message-consumer task to unwind when the agent loop is cancelled before proceeding to teardown anyway. Bounds cancellation so it can never hang on a stream that ignores cancellation.",
    )
    connection_policy: ConnectionPolicy = Field(
        default_factory=ConnectionPolicy,
        description="How hard this agent fights to keep its control channel: retry budget, backoff, and when to stop trying. Handed to the transport, which executes it.",
    )
    shutdown_hook_timeout: float = Field(
        default=20.0,
        description="Maximum seconds a single shutdown hook may run during teardown before it is abandoned. Bounds teardown so it can never hang on a hook that does not return.",
    )
    running: bool = False
    model_config = ConfigDict(arbitrary_types_allowed=True)

    @property
    def journal(self) -> Journal:
        """The ordered record of everything this agent reports (see ``docs/journal.md``)."""
        return self._journal

    def task_gate(self, task: str) -> TaskGate | None:
        """The gate of a task this agent was assigned, if it still knows it.

        A task's state changes enter it (see :class:`~rekuest.state.observable.Mutation`),
        so nothing is changed for a task after its end was reported.
        """
        return self._task_gates.get(task)

    @property
    def caller_postman(self) -> "Postman":
        """What :class:`~arkitekt_runtime.task.Task` and the dependency proxies call through.

        A runtime that can call other actions wires one in (:meth:`use_caller`; rekuest's
        socket agent routes the calls through its server). One that cannot -- a server-
        mode app -- has none, and a call fails at once rather than waiting forever for
        an answer nobody will send.

        Without one, it is a :class:`NoCallerPostman`, whose calls raise
        :class:`NoCallerError`.
        """
        if self._caller_postman is None:
            return NoCallerPostman()
        return self._caller_postman

    def use_caller(self, postman: "Postman") -> None:
        """Wire the postman calls to other actions go through."""
        self._caller_postman = postman

    async def alock(self, key: str, task: str) -> None:
        """Tell the backend a task has acquired a lock.

        Not to one that grants locks across agents: there, ``LOCK`` answers a request,
        and what this agent's own tasks use is its own business. A served agent's clients
        see it.

        Best-effort on purpose: mutual exclusion is provided by the local
        :class:`~rekuest.agents.lock.TaskLock`, and this only *tells* the backend
        about it. A lock must still be acquirable when the reporting channel is down, so a
        failed report is logged rather than raised — otherwise an unreachable backend would
        stop the app from running work it can serialise perfectly well on its own.
        """
        if messages.FEATURE_LOCKS not in self._backend_features:
            await self._areport_lock(messages.Lock(key=key, task=task))

    async def aunlock(self, key: str, task: str | None = None) -> None:
        """Tell the backend a task (``task``, the holder) has released a lock.
        As :meth:`alock`."""
        if messages.FEATURE_LOCKS not in self._backend_features:
            await self._areport_lock(messages.Unlock(key=key, task=task))

    async def areport_waiting(
        self, task: str, lock: str | None = None, held_by: str | None = None
    ) -> None:
        """Tell the backend that a task has to wait for ``lock`` of this agent, or (without
        one) waits no more. Best-effort, as :meth:`alock`."""
        if messages.FEATURE_LOCKS not in self._backend_features or is_probe_task(task):
            return
        await self._areport_lock(
            messages.Waiting(
                task=task,
                lock=lock,
                held_by=None if is_probe_task(held_by) else held_by,
            )
        )

    async def _areport_lock(
        self, message: "messages.Lock | messages.Unlock | messages.Waiting"
    ) -> None:
        """Send a lock report, logging rather than raising if it cannot go out.

        Through the ordered path like every report, so a task's ``LOCK`` comes after
        what it reported before acquiring, and its ``UNLOCK`` after its end.

        A probe's locks are not reported: a probe is ephemeral, the server keeps no
        lock for it and refuses a frame of another kind that names one.
        """
        if is_probe_task(message.task):
            return
        try:
            await self._adispatch(message)
        except Exception:
            logger.warning("Failed to report %s", message, exc_info=True)

    # ------------------------------------------------------------------ locks of others

    async def arequest_locks(self, task: str, locks: Sequence[messages.LockRef]) -> str:
        """Wait until ``task`` has all of ``locks`` of others (RFC-2, Part 6c).

        Returns:
            The request, to give them back by (:meth:`arelease_locks`).

        Raises:
            LockRefused: If it can never have them, or this backend grants none.
        """
        if is_probe_task(task):
            raise LockRefused("A probe cannot hold locks: assign a task instead.")
        if messages.FEATURE_LOCKS not in self._backend_features:
            raise LockRefused("This server grants no locks: it is older than that.")
        request = messages.RequestLocks(task=task, locks=list(locks))
        answer = asyncio.get_running_loop().create_future()
        self._lock_requests[request.id] = answer
        try:
            await self._adispatch(request)
            error = await answer
        except BaseException:
            with contextlib.suppress(Exception):
                await self.arelease_locks(task, request.id)
            raise
        finally:
            self._lock_requests.pop(request.id, None)
        if error is not None:
            raise LockRefused(error)
        return request.id

    async def arelease_locks(self, task: str, request: str) -> None:
        """``task`` is done with the locks of ``request``."""
        await self._adispatch(messages.ReleaseLocks(task=task, request=request))

    async def areport_placement(self, report: messages.Placement) -> None:
        """Say where a thing a task moves is."""
        await self._adispatch(report)

    def _process_lock_message(
        self,
        message: "messages.RequestLock | messages.RequestUnlock | messages.LocksResponse",
    ) -> None:
        if isinstance(message, messages.LocksResponse):
            answer = self._lock_requests.get(message.request)
            if answer is not None and not answer.done():
                answer.set_result(message.error)
            return
        lock = self.locks.get(message.key)
        if lock is None:
            logger.error("Asked for a lock this app does not have: %s", message.key)
            return
        loan = (message.key, message.task)
        wanted = isinstance(message, messages.RequestLock)
        lending, before = self._loans.get(loan, (False, None))
        if wanted and lending:
            return  # asked again while it waits
        if lending and before is not None:
            before.cancel()
        step = self._alend if wanted else self._atake_back
        running = asyncio.create_task(self._aafter(before, step(lock, message.task)))
        self._loans[loan] = (wanted, running)

        def forget(done: "asyncio.Task[None]") -> None:
            if self._loans.get(loan, (False, None))[1] is done:
                del self._loans[loan]

        running.add_done_callback(forget)

    @staticmethod
    async def _aafter(
        before: "asyncio.Task[None] | None", step: Coroutine[Any, Any, None]
    ) -> None:
        """One after the other: a task that asks again at once gets it after it was back."""
        try:
            if before is not None:
                await asyncio.wait([before])
        except BaseException:
            step.close()
            raise
        await step

    async def _alend(self, lock: TaskLock, task: str) -> None:
        if lock.lent_to != task:
            await lock.lend(task)
        await self._adispatch(messages.Lock(key=lock.lock_key, task=task))

    async def _atake_back(self, lock: TaskLock, task: str) -> None:
        await lock.take_back(task)
        await self._adispatch(messages.Unlock(key=lock.lock_key, task=task))

    async def _akeep_lent(self, locks: Sequence[messages.HeldLock]) -> None:
        """The first ``Init`` of this process: what its predecessor lent is still lent."""
        if self._kept_lent:
            return
        self._kept_lent = True
        for held in locks:
            lock = self.locks.get(held.key)
            if lock is not None and not lock.lock.locked():
                await lock.lend(held.task)

    async def areport_pose(self, report: "messages.PoseReport") -> None:
        """Tell the backend where the body of this (movable) agent is.

        Best-effort, as :meth:`alock`: a robot drives on when nobody hears where it is. A probe
        moves it too, but is kept nowhere, so its report names no task.
        """
        if messages.FEATURE_POSE not in self._backend_features:
            if not self._warned_no_pose:
                self._warned_no_pose = True
                logger.warning("This server keeps no poses: they are not reported")
            return
        if is_probe_task(report.task):
            report = report.model_copy(update={"task": None})
        try:
            await self._adispatch(report)
        except Exception:
            logger.warning("Failed to report a pose", exc_info=True)

    async def aget_read_only_proxy(self, key: str) -> AnyState:
        """Acquire a state for a given key, for an actor that only reads it.

        Returns a live view that refuses writes, so declaring a state read-only actually
        means something. See :mod:`rekuest.state.readonly` for what the view does and
        does not cover.
        """
        state = self.states[key]
        view = read_only_view(state, key)
        if view is state:
            logger.debug(
                "State %s cannot be given a read-only view (no instance dict); "
                "handing back the writeable state",
                key,
            )
        return view

    async def aget_write_proxy(
        self, key: str, mutation: Mutation | None = None
    ) -> AnyState:
        """Acquire a state for a given key, for an actor that writes to it.

        With a ``mutation`` (a task's: its id and the locks it holds) the state is
        handed out as that task's write view, so its changes are attributed to it.
        """
        state = self.states[key]
        return write_view(state, mutation) if mutation is not None else state

    async def apatch_event_loop(self) -> None:
        """Patch the event loop to process queued patches in order."""
        if self._event_queue is None:
            raise AgentException("Patch queue is not initialized")

        queue = self._event_queue
        try:
            logger.debug("Starting patch event loop")
            while True:
                item = await queue.async_q.get()
                try:
                    await self._aprocess_queued(item)
                finally:
                    queue.async_q.task_done()
        except asyncio.CancelledError:
            logger.debug("Patch event loop cancelled, shutting down")
            raise

    async def _aprocess_queued(self, item: QueuedItem) -> None:
        """Process one item of the ordered queue. Never raises: the queue must keep going."""
        if isinstance(item, QueuedStep):
            if not item.waiter.done():
                try:
                    item.waiter.set_result(self._take_step(item.task))
                except Exception as e:  # noqa: BLE001 — the caller learns, the queue goes on
                    item.waiter.set_exception(e)
        elif isinstance(item, QueuedMessage):
            try:
                await self._aemit(item.message)
            except Exception as e:
                logger.error(
                    "Could not send %s", type(item.message).__name__, exc_info=True
                )
                if item.waiter is not None and not item.waiter.done():
                    item.waiter.set_exception(e)
                return
            if item.waiter is not None and not item.waiter.done():
                item.waiter.set_result(None)
        elif isinstance(item, QueuedRead):
            if not item.waiter.done():
                item.waiter.set_result(self._read_shrunk_states(item.interfaces))
        elif isinstance(item, QueuedAssign):
            try:
                self._journal.record_assign(item.assign, item.action_key)
            except Exception:
                logger.error(
                    "Could not record assignment %s", item.assign.task, exc_info=True
                )
        else:
            try:
                await self._aprocess_update(item)
            except Exception:
                logger.error(
                    "Could not publish a patch of %s", item.interface, exc_info=True
                )

    def _on_processor(self) -> bool:
        """Whether we are running inside the ordered queue's processor."""
        try:
            return asyncio.current_task() is self._patch_processor_task
        except RuntimeError:
            return False

    def _take_step(self, task: str) -> int | None:
        """Take a task's next step now (on the ordered path)."""
        return self._journal.take_step(task)

    async def areserve_step(self, task: str) -> int | None:
        """Take a task's next step for a child call, in order with what the task
        reported before it; ``None`` when there is none (no session yet, a probe, a
        task this agent does not run).

        Through the ordered queue: a report the task made just before the call is
        still waiting there, and must get the earlier step.
        """
        if is_probe_task(task):
            return None
        queue = self._event_queue
        if queue is None or self._on_processor():
            return self._take_step(task)
        waiter: asyncio.Future[int | None] = asyncio.get_running_loop().create_future()
        queue.async_q.put_nowait(QueuedStep(task=task, waiter=waiter))
        return await waiter

    def _read_shrunk_states(
        self, interfaces: tuple[str, ...]
    ) -> dict[str, JSONSerializable]:
        return {
            interface: copy.deepcopy(self._current_shrunk_states[interface])
            for interface in interfaces
            if interface in self._current_shrunk_states
        }

    async def aread_states(
        self, interfaces: Sequence[str]
    ) -> dict[str, JSONSerializable]:
        """The named states as the server knows them: shrunk, as their patches carry
        them, with every change made before this call applied. A state this agent does
        not have is left out.

        Through the ordered queue, so a change a task made just before is not missed;
        no value is shrunk again (and nothing shelved) to answer.
        """
        names = tuple(interfaces)
        queue = self._event_queue
        if queue is None or self._on_processor():
            return self._read_shrunk_states(names)
        waiter: asyncio.Future[dict[str, JSONSerializable]] = (
            asyncio.get_running_loop().create_future()
        )
        queue.async_q.put_nowait(QueuedRead(interfaces=names, waiter=waiter))
        return await waiter

    def state_required_locks(self, interface: str) -> tuple[str, ...]:
        """The locks an action taking the state ``interface`` holds (none for a
        state this agent does not have)."""
        cls = self.app_registry.state_interface_classes.get(interface)
        if cls is None:
            return ()
        return tuple(self.app_registry.structure_registry.state_for(cls).required_locks)

    async def areserve_call_step(self, task: str) -> int | None:
        """The step of ``task`` a child call it makes now takes (its ``ASSIGN_REQUEST``
        ``parent_step``): the task's next step, ``None`` when there is none to take."""
        return await self.areserve_step(task)

    async def arecord_effect(
        self, task: str, effect: messages.EffectKind, value: float | str
    ) -> None:
        """Record a value ``task`` took from outside itself (``EFFECT``)."""
        await self._adispatch(messages.Effect(task=task, effect=effect, value=value))

    def publish_update(self, interface: str, patches: Sequence[Patch]) -> None:
        """Take one update of a state from whoever made it (a task's view, the state
        itself): the operations that make it up, in order. It is reported as one frame."""

        if self._event_queue is None:
            raise AgentException("Patch queue is not initialized")
        if not patches:
            return
        for patch in patches:
            if patch.correlation_id is None and patch.lifecycle is None:
                # Outside any task: the agent's own phase, if it is in one.
                patch.lifecycle = self._patch_lifecycle
        update = QueuedUpdate(interface=interface, patches=list(patches))
        with self._held_updates_lock:
            if self._held_updates is not None:
                self._held_updates.append(update)
                return
            self._event_queue.sync_q.put(update)

    @contextlib.contextmanager
    def _in_lifecycle(self, lifecycle: str) -> Iterator[None]:
        """Patches made outside a task in the block say ``lifecycle``."""
        previous, self._patch_lifecycle = self._patch_lifecycle, lifecycle
        try:
            yield
        finally:
            self._patch_lifecycle = previous

    async def _aprocess_update(self, queued: QueuedUpdate) -> None:
        """Apply one update to what the backend knows of the state, and report it: one
        revision, one frame, whatever the number of operations."""
        interface = queued.interface
        first = queued.patches[0]

        if interface not in self._current_shrunk_states:
            self._current_shrunk_states[interface] = await self.ashrink_state(
                interface=interface,
                state=self.states[interface],
            )

        ops: list[messages.StateOp] = []
        again: list[str] = []
        for patch in queued.patches:
            name = patch.path.split("/", 2)[1]
            field = (interface, name)
            whole = patch.path == f"/{name}"
            if field in self._stale_fields and not whole:
                # On top of a change nobody was told of, this one means something else.
                again.append(name)
                continue
            try:
                # A value this shrink shelves was shelved by the changing task.
                with task_id_scope(patch.correlation_id):
                    shrunk_value = await self._ashrink_patch_value(interface, patch)
                self._aapply_patch_to_shrunk_state(interface, patch, shrunk_value)
            except Exception:
                logger.error(
                    "Could not report a change of %s%s; it is reported with the next "
                    "one that can be",
                    interface,
                    patch.path,
                    exc_info=True,
                )
                self._stale_fields.add(field)
                if not whole:
                    again.append(name)
                continue
            if whole:
                self._stale_fields.discard(field)
            ops.append(
                messages.StateOp(op=patch.op, path=patch.path, value=shrunk_value)
            )

        for name in dict.fromkeys(again):
            # Queued behind what was changed until now, all of which it holds.
            report_again(self.states[interface], name)
        if not ops:
            return

        self.global_revision += 1
        if self.global_revision % self.snapshot_interval == 0:
            # Before the update that reaches this revision, and already containing it.
            await self._aemit(
                messages.StateSnapshot(
                    session_id=self.current_session,
                    global_rev=self.global_revision,
                    snapshots={
                        interface: copy.deepcopy(shrunk_state)
                        for interface, shrunk_state in self._current_shrunk_states.items()
                    },
                )
            )

        await self._aemit(
            messages.StateUpdate(
                state=interface,
                global_rev=self.global_revision,
                ops=ops,
                task=first.correlation_id,
                lifecycle=first.lifecycle,
                qualifiers=list(first.qualifiers) or None,
            ),
        )

    async def _ashrink_patch_value(
        self, interface: str, patch: Patch
    ) -> JSONSerializable | None:
        if patch.op not in ("add", "replace"):
            return None

        if patch.port is None:
            raise AgentException(f"No state schema found for interface {interface}")

        structure_registry = self.get_structure_registry_for_interface(interface)
        return await ashrink_return(patch.port, patch.value, structure_registry, self)

    def _aapply_patch_to_shrunk_state(
        self,
        interface: str,
        patch: Patch,
        shrunk_value: JSONSerializable | None,
    ) -> None:
        patch_document: dict[str, JSONSerializable] = {
            "op": patch.op,
            "path": patch.path,
        }
        if patch.op != "remove":
            patch_document["value"] = _as_sent(shrunk_value)

        jsonpatch.apply_patch(
            self._current_shrunk_states[interface],
            [patch_document],
            in_place=True,
        )

    async def acollect(self, key: str) -> None:
        """Drop a drawer (named by its resource id) and record it: a numbered
        ``UNSHELVE``. Nothing is awaited from the backend."""
        # An unknown drawer (already dropped, or shelved before a teardown) is dropped
        # all the same: the backend may still list it.
        self.drop_drawer(key)
        await self._adispatch(messages.Unshelve(drawer=key))

    def drop_drawer(self, key: str) -> None:
        """Let go of a value without a word to the backend."""
        with self._shelve_lock:
            self.shelve.pop(key, None)
            self._drawers.pop(key, None)

    def _drop_probe_values(self, task: str) -> None:
        """A probe is over: drop what it shelved. No server knows whose it was."""
        if not is_probe_task(task):
            return
        for key in [k for k, d in list(self._drawers.items()) if d.run == task]:
            self.drop_drawer(key)
            self._dispatch_nowait(messages.Unshelve(drawer=key))

    async def _acreate_session(self) -> str:
        """Mint the identifier for this run, however the backend does that."""
        return await self.backend.acreate_session()

    def get_locks_for_keys(self, keys: Sequence[str]) -> list[TaskLock]:
        """Get the locks for the given keys.

        Args:
            keys: The keys to get the locks for.
        Returns:
            The list of locks for the given keys.
        """
        return [self.locks[key] for key in keys if key in self.locks]

    def collect_from_registry(self) -> None:
        """Collect state schemas, hooks, sync keys and locks from the app registry.

        The actual implementation/state/blok payload is assembled (and validated)
        lazily by ``AppRegistry.to_implement_agent_input`` at registration time; this
        only populates the runtime bookkeeping the agent needs while running.
        """
        app_registry = self.app_registry

        # Collect state schemas
        for interface, schema in app_registry.states.items():
            self._collected_state_schemas[interface] = schema.definition

        # Collect startup hooks, shutdown hooks and background workers
        # The registry holds declarations; the agent runs them.
        for name, hook in app_registry.hooks_registry.startup_hooks.items():
            self._collected_startup_hooks[name] = materialize_hook(hook)
        for name, shutdown_hook in app_registry.hooks_registry.shutdown_hooks.items():
            self._collected_shutdown_hooks[name] = materialize_hook(shutdown_hook)
        for name, worker in app_registry.hooks_registry.background_worker.items():
            self._collected_background_workers[name] = materialize_hook(worker)

        # Build the runtime task locks
        for lock_schema in app_registry.get_locks():
            if lock_schema.key not in self.locks:
                self.locks[lock_schema.key] = TaskLock(self, lock_schema)

    def get_structure_registry_for_interface(self, interface: str) -> StructureRegistry:
        """Get the structure registry for a given interface from the app registry.

        Args:
            interface: The interface to get the registry for.

        Returns:
            The structure registry for the interface.
        """

        try:
            return self.app_registry.get_registry_for_interface(interface)
        except (KeyError, AssertionError) as e:
            raise AgentException(
                f"No structure registry found for interface {interface}"
            ) from e

    def _shelve_frame(
        self,
        identifier: Identifier,
        value: Any,  # noqa: ANN401
        label: str | None,
        description: str | None,
        task: str | None,
    ) -> messages.Shelve:
        """Mint a resource id, keep ``value`` under it, and build its ``SHELVE``.

        Raises:
            TaskClosedError: If ``task`` has ended: nothing would ever drop the value.
            MemoryFull: If the app would hold more than its ``memory_limit``.
        """
        gate = self._task_gates.get(task) if task is not None else None
        if gate is None and is_probe_task(task):
            raise TaskClosedError(f"Probe {task} ended long ago: it keeps nothing.")
        registry = self.app_registry
        structure = registry.structure_registry.identifier_memory_structure_map.get(
            str(identifier)
        )
        assignment = self.managed_assignments.get(task) if task is not None else None
        drawer = Drawer(
            identifier=str(identifier),
            value=id(value),
            size=size_of(structure, value),
            run=(assignment.root if assignment is not None else None) or task,
        )
        limit = registry.memory_limit
        hardware = detect_hardware().model_dump() if limit is not None else {}
        frame = messages.Shelve(
            identifier=str(identifier),
            resource_id=uuid.uuid4().hex,
            label=label if label else str(value),
            description=description,
            # The server takes no SHELVE naming a probe: the agent drops the value itself.
            task=None if is_probe_task(task) else task,
        )
        # Inside the task's gate: its end waits for this, and then drops what a probe kept.
        with gate.held() if gate is not None else contextlib.nullcontext():
            with self._shelve_lock:
                if limit is not None:
                    check_limit(limit, drawer, self._drawers.values(), hardware)
                self.shelve[frame.resource_id] = value
                self._drawers[frame.resource_id] = drawer
        return frame

    def put_on_shelve(
        self,
        identifier: Identifier,
        value: Any,  # noqa: ANN401
        label: str | None = None,
        description: str | None = None,
        task: str | None = None,
    ) -> dict[str, str]:
        """Shelve a value, at once: the agent mints its ``resource_id`` (uuid4 hex),
        keeps the value, and sends a numbered ``SHELVE``. Nothing is replied.

        Returns the value's reference, ``{"__identifier": ..., "object": resource_id}``.
        ``task`` is the task shelving it (by default, the running one).
        """
        frame = self._shelve_frame(
            identifier, value, label, description, task or current_task_id.get()
        )
        self._dispatch_nowait(frame)
        return {"__identifier": str(identifier), "object": frame.resource_id}

    async def aput_on_shelve(
        self,
        identifier: Identifier,
        value: Any,  # noqa: ANN401
    ) -> str:
        """Shelve a value (see :meth:`put_on_shelve`) and return its resource id.

        Its label and description are asked of the value first (``aget_label``/
        ``aget_description``, else ``str(value)``). On the ordered path (shrinking a
        state patch) the ``SHELVE`` is numbered right away, before the patch that
        references it.
        """
        label = await value.aget_label() if hasattr(value, "aget_label") else None
        description = (
            await value.aget_description()
            if hasattr(value, "aget_description")
            else None
        )
        frame = self._shelve_frame(
            identifier, value, label, description, current_task_id.get()
        )
        try:
            await self._adispatch(frame)
        except (
            BaseException
        ):  # cancelled, say: nobody gets the id, so nobody collects it
            self.drop_drawer(frame.resource_id)
            self._dispatch_nowait(messages.Unshelve(drawer=frame.resource_id))
            raise
        return frame.resource_id

    def _dispatch_nowait(self, message: messages.FromAgentMessage) -> None:
        """Report a message from synchronous code (the loop's, or a worker thread's):
        queued behind everything before it, or (with no queue to put it on) sent from
        a task of its own."""
        try:
            loop: asyncio.AbstractEventLoop | None = asyncio.get_running_loop()
        except RuntimeError:
            loop = None
        queue = self._event_queue
        if loop is None and queue is not None:
            queue.sync_q.put(QueuedMessage(message=message))  # from a worker thread
            return
        if self._enqueue(message):
            return
        if loop is None:
            logger.warning("No running event loop; %s is not reported", message)
            return
        task = loop.create_task(self._aemit(message))
        self._dispatch_tasks.add(task)
        task.add_done_callback(self._dispatch_tasks.discard)

    async def aget_from_shelve(self, key: str) -> Any:  # noqa: ANN401
        """Get a value from the shelve. This is used to get values from the
        shelve for the agent and all the actors that are spawned from it.
        """
        try:
            return self.shelve[key]
        except KeyError:
            raise ObjectGone(
                f"The object {key} is gone: the workflow it was made in ended or "
                "collected it, or this agent was restarted. Make it and use it in one "
                "workflow, or keep it in the app's context."
            ) from None

    async def process(self, message: messages.ToAgentMessage) -> None:
        """Route one inbound message to the concern that owns it.

        The four groups below are the actual seams in this protocol, and keeping them
        apart is what stops connection bookkeeping, provider work and caller work from
        being read as one thing:

        * **session** — the connection's own bookkeeping: the ``Init`` acknowledging our
          ``Register``, and the ``JournalAck`` that ends a report's retention.
        * **provider** — work the backend assigns *to* this agent, routed to actors.
        * **caller** — answers to work this agent delegated, routed to the caller postman.
        * **shelve** — local memory the backend asks us to release.
        """
        logger.info(f"Agent received {message}")

        if isinstance(message, (messages.Init, messages.ProtocolError)):
            await self._aprocess_acknowledgement(message)
        elif isinstance(
            message,
            (
                messages.Assign,
                messages.Cancel,
                messages.Interrupt,
                messages.Pause,
                messages.Resume,
                messages.Decide,
            ),
        ):
            await self._aprocess_provider_message(message)
        elif isinstance(message, messages.Inquire):
            await self._aanswer_inquiry(message)
        elif isinstance(message, messages.BlokRefused):
            await self._aprocess_blok_refused(message)
        elif isinstance(
            message,
            (messages.RequestLock, messages.RequestUnlock, messages.LocksResponse),
        ):
            self._process_lock_message(message)
        elif isinstance(message, messages.Collect):
            for key in message.drawers:
                await self.acollect(key)
        else:
            await self._aprocess_runtime_message(message)

    async def _aprocess_acknowledgement(
        self, message: "messages.Init | messages.ProtocolError"
    ) -> None:
        """The backend's answer to this agent's registration.

        ``Init`` acknowledges ``Register`` -- and the declaration it carried -- and
        releases anyone waiting in :meth:`aconnect`; a ``ProtocolError`` before it is
        the backend refusing the registration. A runtime records what it needs from
        ``Init`` in :meth:`_record_init` (before the waiter is released) and follows up
        in :meth:`_aafter_init`.
        """
        if isinstance(message, messages.Init):
            if not self._is_current_init(message):
                logger.info("Ignoring the Init of a connection that is gone")
                return
            self._backend_features = frozenset(message.features)
            await self._akeep_lent(message.locks)
            self._record_init(message)
            for diagnostic in message.diagnostics:
                where = f" (at {diagnostic.path})" if diagnostic.path else ""
                warnings.warn(
                    f"{diagnostic.code}: {diagnostic.message}{where}",
                    CatalogWarning,
                    stacklevel=2,
                )
            self._connected_event.set()
            await self._aafter_init(message)
            await self._anotify_connection(ConnectionState.REGISTERED)
        elif not self._connected_event.is_set():
            # Before Init, a protocol error is the backend refusing our Register: the
            # declaration did not fit (catalog mismatch, ownership conflict), or the
            # backend predates socket registration and rejects the fields it carries.
            raise AgentException(
                f"The backend refused this agent's registration: {message.error}"
            )
        else:
            raise AgentException(
                "Received a protocol error from the backend. This usually means "
                f"the agent sent a message the backend could not process: {message.error}"
            )

    def _is_current_init(self, message: messages.Init) -> bool:
        """Whether ``Init`` answers the connection this agent is on now (always, in the
        core: only a transport that reconnects can be answered late)."""
        return True

    def task_status(self, task: str) -> messages.TaskStatus:
        """What this agent knows of a task, from memory: asking never touches the task.

        ``UNKNOWN`` is a strong thing to say (the backend ends the task as lost on it), so
        it is said last: for a task that is neither held for the app to start, nor under
        way, nor one whose end this agent remembers reporting.
        """
        if task in self.managed_assignments:
            gate = self._task_gates.get(task)
            if gate is not None and gate.closed:
                return (
                    messages.TaskStatus.ENDED
                )  # its end is reported; the books follow
            reported = self._task_reports.get(task)
            return (
                reported.status if reported is not None else messages.TaskStatus.WAITING
            )
        if any(
            isinstance(held, messages.Assign) and held.task == task
            for held in self._held_provider_messages
        ):
            return messages.TaskStatus.WAITING
        if task in self._finished_tasks:
            return messages.TaskStatus.ENDED
        return messages.TaskStatus.UNKNOWN

    def known_tasks(self) -> list[str]:
        """Every task :meth:`task_status` would not call ``UNKNOWN``: held for the app to
        start, under way, or ended with this agent still remembering it.

        Said on every ``Register``. A backend that had a task of this process under way and
        does not find it here ends it as lost, so this must never leave out a task
        :meth:`task_status` knows: the two are kept side by side.
        """
        held = [
            message.task
            for message in self._held_provider_messages
            if isinstance(message, messages.Assign)
        ]
        return list(
            dict.fromkeys([*self.managed_assignments, *held, *self._finished_tasks])
        )

    async def _aanswer_inquiry(self, inquiry: messages.Inquire) -> None:
        """Answer at once, straight to the transport: an answer is not a report, has no
        position, and must not wait behind the reports that do."""
        reported = self._task_reports.get(inquiry.task)
        await self.transport.asend(
            messages.InquiryAnswer(
                task=inquiry.task,
                status=self.task_status(inquiry.task),
                request=inquiry.request,
                step=self._journal.step_of(inquiry.task) or None,
                reported_at=reported.at if reported is not None else None,
                progress=reported.progress if reported is not None else None,
                message=reported.message if reported is not None else None,
            )
        )

    def _note_report(self, message: messages.FromAgentMessage) -> None:
        """Keep what a task's report says of where the task stands, for an inquiry."""
        task = getattr(message, "task", None)
        if not isinstance(task, str) or not isinstance(
            message, messages.FromAgentEvent
        ):
            return
        reported = self._task_reports.get(task)
        if reported is None:
            if not isinstance(message, messages.Started):
                return  # nothing is kept for a task that has not started, or has ended
            reported = self._task_reports[task] = _Reported()
        reported.at = time.time()
        if isinstance(message, messages.Paused):
            reported.status = messages.TaskStatus.PAUSED
        elif isinstance(message, messages.Held):
            reported.status = messages.TaskStatus.HELD
        elif isinstance(message, (messages.Started, messages.Resumed)):
            reported.status = messages.TaskStatus.RUNNING
        elif isinstance(message, messages.Progress):
            if message.progress is not None:
                reported.progress = message.progress
            reported.message = message.message or reported.message
        elif isinstance(message, messages.Log):
            reported.message = message.message

    def _record_init(self, message: messages.Init) -> None:
        """Record what the runtime needs from ``Init`` (nothing in the core)."""

    async def _aafter_init(self, message: messages.Init) -> None:
        """Follow up on ``Init`` once connected (nothing in the core)."""

    async def _aprocess_runtime_message(self, message: messages.ToAgentMessage) -> None:
        """A message only this agent's runtime understands.

        The core routes provider work and ``Collect``; the rest of the protocol --
        the connection's own session bookkeeping, answers to work this agent
        delegated, shelve replies -- belongs to the runtime whose transport carries
        it (rekuest's socket agent overrides this).
        """
        raise AgentException(f"Unknown message type {type(message)}")

    # ---------------------------------------------------------------- session

    # --------------------------------------------------------------- provider

    async def _aprocess_provider_message(
        self,
        message: "messages.Assign | messages.Cancel | messages.Interrupt | messages.Pause | messages.Resume | messages.Decide",
    ) -> None:
        """Route work the backend assigned to this agent to the actor running it.

        Held until activation is through: the backend may dispatch as soon as it has
        acknowledged the agent, but the states and contexts an actor needs come from the
        startup hooks that run after ``Init``.
        """
        if not self._provider_ready:
            self._held_provider_messages.append(message)
            return
        await self._arun_provider_message(message)

    async def _arun_provider_message(
        self,
        message: "messages.Assign | messages.Cancel | messages.Interrupt | messages.Pause | messages.Resume | messages.Decide",
    ) -> None:
        if isinstance(message, messages.Assign):
            await self._aassign_to_actor(message)
        else:
            await self._aforward_to_running_actor(message)

    async def _arelease_held_provider_messages(self) -> None:
        """Run what the backend assigned during activation, in arrival order, then open up.

        Still holding while replaying, so a message arriving mid-replay queues behind the
        held ones instead of overtaking them.
        """
        while self._held_provider_messages:
            message = self._held_provider_messages.pop(0)
            await self._arun_provider_message(message)  # type: ignore[arg-type]
        self._provider_ready = True

    def _complete_resume(self, message: messages.Assign) -> messages.Assign:
        """Add to a resumed workflow's journal what only this process still holds.

        The server builds the journal from what it received. A value the dead process took
        but never got to send is missing from it, and a resumed run would take a new one.
        An agent that keeps what it has not yet sent (a journal on disk) completes it here.
        Returns the assignment unchanged by default.
        """
        return message

    async def _aassign_to_actor(self, message: messages.Assign) -> None:
        """Hand a new assignment to its actor, spawning the actor if needed.

        A failure anywhere here is reported as ``Critical`` against the task, so the backend
        learns the assignment died rather than waiting on it. It is NOT re-raised: the failure
        belongs to this one assignment (unknown interface, an actor that would not spawn), and
        propagating it tears the whole agent down — abandoning every other assignment it is
        running over a problem that has already been reported.

        The same task id may arrive twice (a backend that sends a command again after a
        dropped connection; a HookAgent's pickup watchdog), and running it twice is never
        what anyone meant.
        """
        if await self._ais_duplicate_assign(message):
            return
        if message.resume is not None:
            message = self._complete_resume(message)
            assert message.resume is not None
            postman = self.caller_postman
            if isinstance(postman, ReplaysCalls):
                postman.begin_replay(
                    message.task, message.resume.calls, message.resume.code_changed
                )
        # From here on the task can end, and after its end nothing more is recorded
        # for it: its reports and state changes enter this gate.
        self._task_gates[message.task] = TaskGate()
        # Its own from here on, before anything is awaited: asked about it meanwhile, this
        # agent must not say it does not know the task (the backend would end it as lost).
        self.managed_assignments[message.task] = message
        await self._anotify_task(
            TaskEvent(
                task_id=message.task,
                action=message.interface,
                kind=TaskEventKind.ASSIGNED,
                arguments=dict(message.args),
            )
        )
        # ...and it is this process's: numbered by step (unless it is a probe).
        self._journal.begin_task(message.task)
        if message.resume is not None:
            # A workflow resumed after its agent died: its steps go on where they were.
            self._journal.resume_from(message.task, message.resume.last_step)
        try:
            actor = self.managed_actors.get(message.interface)
            if actor is None:
                # aspawn_actor_from_assign records the assignment itself.
                actor = await self.aspawn_actor_from_assign(message)
            else:
                self.managed_assignments[message.task] = message
            self.running_assignments[message.task] = actor.id
            await actor.apass(message)
        except Exception as e:
            await self._adispatch(
                messages.Critical(
                    task=message.task,
                    error=f"Not able to create actor for interface {message.interface}: {e}",
                )
            )
            logger.error(
                f"Could not start assignment {message.task} on {message.interface}",
                exc_info=True,
            )

    async def _ais_duplicate_assign(self, message: messages.Assign) -> bool:
        """Whether this Assign is a redelivery of a task we already have — and answer it.

        * still running → a ``Log`` tells the backend the task *was* picked up (any report
          does; a ``Progress`` would reset the progress the user sees);
        * finished, report not yet acked → the retained terminal report is re-sent, which is
          exactly what the backend is missing;
        * finished and acked → the backend already has the outcome; nothing to say.
        """
        task = message.task
        if task in self.managed_assignments:
            logger.warning(f"Ignoring duplicate Assign for running task {task}")
            await self._adispatch(
                messages.Log(
                    task=task,
                    message="Duplicate assign ignored: the task is already running.",
                    level="DEBUG",
                )
            )
            return True
        if await self._aresend_retained_report(task):
            return True
        if task in self._finished_tasks:
            logger.warning(f"Ignoring duplicate Assign for finished task {task}")
            return True
        return False

    async def _aresend_retained_report(self, task: str) -> bool:
        """Re-send a finished task's report its backend never confirmed; whether one was.

        The core retains nothing (see :meth:`_retain_emitted`), so there is none.
        """
        return False

    async def _aforward_to_running_actor(
        self,
        message: "messages.Cancel | messages.Interrupt | messages.Pause | messages.Resume | messages.Decide",
    ) -> None:
        """Forward a lifecycle control message to the actor running that task."""
        if message.task not in self.managed_assignments:
            # Nothing is said about a task this agent does not have. It has ended and said
            # so, or it was a process before this one that had it (the backend ended that
            # work when this process registered), or the backend will learn by asking
            # (``Inquire`` is answered ``UNKNOWN``). A ``Critical`` from here would be this
            # agent ending a task it knows nothing of: one given anew, perhaps, whose
            # assign is the next command in line.
            logger.warning(
                "Ignoring %s for task %s, which this agent does not have",
                type(message).__name__,
                message.task,
            )
            return

        if isinstance(message, messages.Decide):
            # The decision a held task waited for: it is at work again.
            reported = self._task_reports.get(message.task)
            if reported is not None and reported.status is messages.TaskStatus.HELD:
                reported.status = messages.TaskStatus.RUNNING
        assignment = self.managed_assignments[message.task]
        actor = self.managed_actors[assignment.interface]
        await actor.apass(message)

    async def _aprocess_blok_refused(self, message: "messages.BlokRefused") -> None:
        """Hand a refused blok to the actor whose task sent it; for a task gone since,
        there is nobody left to tell, so it is only logged."""
        assignment = self.managed_assignments.get(message.task)
        actor = (
            self.managed_actors.get(assignment.interface)
            if assignment is not None
            else None
        )
        if actor is None:
            logger.warning(
                "The blok of task %s was refused, and the task is gone: %s",
                message.task,
                message.reason,
            )
            return
        await actor.apass(message)

    # ----------------------------------------------------------------- caller

    def _fail_pending_requests(self, error: Exception) -> None:
        """Fail whatever this agent is still waiting on its backend for."""
        for answer in self._lock_requests.values():
            if not answer.done():
                answer.set_exception(error)
        for _, loan in list(self._loans.values()):
            loan.cancel()

    async def atear_down(self) -> None:
        """Tears down the agent. This is used to tear down the agent
        and all the actors that are spawned from it.

        The shelve is emptied however teardown ends: nothing can reference a
        shelved value once the agent has stopped.

        Runs once per connect: a repeated call returns at once.
        """
        if self._torn_down:
            return
        self._torn_down = True
        try:
            await self._atear_down()
        finally:
            self.shelve.clear()
            self._drawers.clear()

    async def _atear_down(self) -> None:
        logger.info("Tearing down the agent")

        # A failed aconnect leaves the consumer running; aloop stops it itself.
        if self._consume_task is not None:
            await self._astop_consume_task(self._consume_task)
            self._consume_task = None
        self._fail_pending_requests(AgentException("The agent was torn down"))

        for background_task in list(self._background_tasks.values()):
            background_task.cancel()

        for background_task in list(self._background_tasks.values()):
            try:
                await background_task
            except asyncio.CancelledError:
                pass

        # Stop in-flight assignments before the shutdown hooks run, so hooks tear down
        # resources with no work still using them. Bounded, because an actor that
        # swallows cancellation must not be able to hang teardown.
        await self._astop_disconnect_watchdog()
        await self._acancel_actors()

        # Runs while the patch processor, the queue and the transport are still
        # alive, so a hook that touches state still gets its patches flushed by the
        # bounded join below.
        await self.arun_shutdown_hooks()

        # Whoever still changes a state (a thread of the app's) changes the next run's
        # no more than this one's.
        for state in self.states.values():
            let_go(state)

        if self._event_queue is not None:
            # Best-effort flush of queued patches before stopping the processor.
            # Bounded by a timeout so teardown can never hang on a patch that was
            # enqueued but will not be consumed (e.g. published during shutdown).
            try:
                await asyncio.wait_for(
                    self._event_queue.async_q.join(), timeout=self.teardown_join_timeout
                )
            except (TimeoutError, RuntimeError):
                logger.warning(
                    "Timed out flushing queued patches during teardown; "
                    "closing the patch queue anyway"
                )

        if self._patch_processor_task is not None:
            self._patch_processor_task.cancel()
            try:
                await self._patch_processor_task
            except (asyncio.CancelledError, RuntimeError):
                pass

        if self._event_queue is not None:
            queue = self._event_queue
            # From here on, reports go straight to the transport.
            self._event_queue = None
            self._release_queued_waiters(queue)
            try:
                await queue.aclose()
            except RuntimeError:
                pass

        await self.astop_background()
        await self._abefore_disconnect()
        await self.transport.adisconnect()

        # Reset the connected signal and stored receiver so a subsequent run of a
        # re-entered agent waits for a fresh Init instead of observing stale state.
        self._connected_event.clear()
        self._receiver = None
        self._provider_ready = True
        self._held_provider_messages.clear()

    async def _abefore_disconnect(self) -> None:
        """Last teardown step with the socket up; teardown's reports are queued."""

    def _release_queued_waiters(self, queue: "janus.Queue[QueuedItem]") -> None:
        """Unblock whoever still waits on a report the stopped processor never sent."""
        dropped = 0
        while True:
            try:
                item = queue.async_q.get_nowait()
            except (asyncio.QueueEmpty, RuntimeError):
                break
            queue.async_q.task_done()
            dropped += 1
            if (
                isinstance(item, (QueuedMessage, QueuedStep))
                and item.waiter is not None
            ):
                if not item.waiter.done():
                    item.waiter.set_result(None)
        if dropped:
            logger.warning("%d queued report(s) were not sent before teardown", dropped)

    leaves_stopped_tasks_to_backend: ClassVar[bool] = False
    """Whether the tasks this agent stops when it is torn down are left unreported.

    ``False`` here: an agent with nobody watching over it says ``Critical``, or whoever
    waits for the task would never hear of its end. An agent whose backend notices that the
    process is gone, and then does with each task what its caller asked for when it was
    lost (rekuest's socket agent), says nothing: a ``Critical`` from a process that is
    merely being restarted would end a workflow that was to go on in the next one."""

    def abandon_task(self, task: str) -> None:
        """Stop keeping a task that ends here without a report: its gate closes, so nothing
        more is recorded for it, and it is no longer one this agent manages (assigned anew,
        it is taken as new)."""
        gate = self._task_gates.get(task)
        if gate is not None:
            gate.close()
        self._settle_states(task)
        self.running_assignments.pop(task, None)
        self.managed_assignments.pop(task, None)
        self._task_reports.pop(task, None)
        self._drop_probe_values(task)
        self._task_ended(task)

    async def _acancel_actors(self) -> None:
        """Cancel every managed actor's in-flight work, reporting each cancellation.

        Nothing used to do this: teardown looped over a ``managed_actor_tasks`` dict that
        was never populated, so assignments were simply abandoned mid-flight and the
        backend was never told. ``Actor.acancel`` already did the right thing; it just had
        no caller.
        """
        if self.leaves_stopped_tasks_to_backend:
            # Closed first: the ``Critical`` each actor says as it stops its tasks is then
            # dropped at the task's gate, with whatever the unwinding still reports.
            for task in list(self.managed_assignments):
                self.abandon_task(task)
        for interface, actor in list(self.managed_actors.items()):
            try:
                await asyncio.wait_for(
                    actor.acancel(), timeout=self.actor_cancel_timeout
                )
            except TimeoutError:
                logger.warning(
                    "Actor %s did not finish cancelling within %.2fs; abandoning it",
                    interface,
                    self.actor_cancel_timeout,
                )
            except Exception:
                logger.error(
                    "Actor %s failed while being cancelled", interface, exc_info=True
                )

    async def aon_connection_change(self, healthy: bool) -> None:
        """React to the transport's link coming up or going down.

        This is the signal the agent never used to get. The transport retries a
        dropped socket transparently, so ``areceive()`` does not end and nothing
        above ever learned that control had been lost — an action that is only safe
        while it can be cancelled kept running regardless.

        Note this does *not* set ``_connected_event`` on link-up: that event means
        "the backend has acknowledged us", which only an ``Init`` can establish.
        """
        if healthy:
            await self._astop_disconnect_watchdog()
        else:
            self._connected_event.clear()
            self._start_disconnect_watchdog()
            await self._anotify_connection(ConnectionState.DISCONNECTED)

    async def _anotify_connection(self, state: ConnectionState) -> None:
        """Tell the listener, if there is one. Link-up alone is never reported: only
        an ``Init`` makes the agent registered."""
        if self.connection_listener is None:
            return
        try:
            await self.connection_listener(state)
        except Exception:
            logger.warning(
                "The connection listener failed on %s", state.value, exc_info=True
            )

    def _task_event_of(self, message: messages.FromAgentMessage) -> TaskEvent | None:
        """What a task's report means to a task listener; ``None`` for anything else."""
        details: dict[str, Any]
        if isinstance(message, messages.Progress):
            kind, details = (
                TaskEventKind.PROGRESS,
                {
                    "progress": message.progress,
                    "message": message.message,
                },
            )
        elif isinstance(message, messages.Yield):
            kind, details = TaskEventKind.YIELDED, {}
        elif isinstance(message, messages.Completed):
            kind, details = TaskEventKind.DONE, {}
        elif isinstance(message, (messages.Failed, messages.Critical)):
            kind, details = TaskEventKind.FAILED, {"error": message.error}
        elif isinstance(message, (messages.Cancelled, messages.Interrupted)):
            kind, details = TaskEventKind.CANCELLED, {}
        else:
            return None
        return TaskEvent(
            task_id=message.task,
            action=self._action_key_for(message) or message.task,
            kind=kind,
            **details,
        )

    async def _anotify_task(self, event: TaskEvent) -> None:
        """Tell the task listener, if there is one."""
        if self.task_listener is None:
            return
        try:
            await self.task_listener(event)
        except Exception:
            logger.warning(
                "The task listener failed on %s of %s",
                event.kind.value,
                event.task_id,
                exc_info=True,
            )

    def _start_disconnect_watchdog(self) -> None:
        """Begin counting down the grace periods of disconnect-sensitive actors."""
        if (
            self._disconnect_watchdog_task is not None
            and not self._disconnect_watchdog_task.done()
        ):
            return
        self._disconnect_watchdog_task = asyncio.create_task(
            self._adisconnect_watchdog()
        )

    async def _astop_disconnect_watchdog(self) -> None:
        """Stand the watchdog down, because the link is back (or we are shutting down)."""
        task = self._disconnect_watchdog_task
        self._disconnect_watchdog_task = None
        if task is not None and not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task

    async def _adisconnect_watchdog(self) -> None:
        """Cancel each disconnect-sensitive actor once its grace period expires.

        Only actors whose action declared ``on_disconnect=CANCEL`` are touched;
        everything else keeps running, which is what makes a long acquisition safe
        to leave alone while a stage motor is not.
        """
        down_at = time.monotonic()
        pending = sorted(
            (
                actor
                for actor in list(self.managed_actors.values())
                if actor.policy.cancels_on_disconnect and actor.has_running_tasks()
            ),
            key=lambda actor: actor.policy.grace,
        )
        if not pending:
            return

        for actor in pending:
            remaining = actor.policy.grace - (time.monotonic() - down_at)
            if remaining > 0:
                await asyncio.sleep(remaining)

            # Deadline expiry and link-up can interleave, so a reconnect that lands
            # just after the sleep would otherwise kill work that could have carried
            # on — or worse, kill it while the link is already healthy again.
            if self.transport.connected:
                logger.info(
                    "Link recovered before the grace period elapsed; not cancelling"
                )
                return
            if not actor.has_running_tasks():
                continue

            down_for = time.monotonic() - down_at
            reason = (
                f"cancelled by agent policy: control channel lost for {down_for:.1f}s"
            )
            try:
                await asyncio.wait_for(
                    actor.acancel_for_policy(reason),
                    timeout=self.actor_cancel_timeout,
                )
            except TimeoutError:
                logger.warning(
                    "Actor %s did not stop within %.2fs of the disconnect policy firing",
                    actor.id,
                    self.actor_cancel_timeout,
                )
            except Exception:
                logger.error(
                    "Actor %s failed while being stopped by policy",
                    actor.id,
                    exc_info=True,
                )

    async def aget_hash(self) -> str:
        """A stable hash of this agent's definition, used to skip re-registration.

        The backend does not compute this: it stores whatever hash ``Register`` carries
        and hands it back on ``Init``, skipping the reconciliation when the two match. So
        this only has to be *stable across runs of the same definition* — which is exactly
        what makes that comparison meaningful. Keys are sorted so that
        dictionary ordering cannot change the digest.
        """
        agent_input = self.app_registry.to_registered_agent_input(
            name=self.name, description=self.description
        )
        canonical = json.dumps(
            json.loads(agent_input.model_dump_json(by_alias=True, exclude_none=True)),
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(canonical.encode()).hexdigest()

    async def _adispatch(self, message: messages.FromAgentMessage) -> None:
        """Report a message: through the ordered queue, behind everything made before it.

        Task reports, lock changes and the session baseline all go through here, and
        state updates through :meth:`publish_update`, into one queue. Its processor
        numbers each message in the journal and hands it to the
        transport (:meth:`_aemit`), so the order on the wire is the order things
        happened: a ``COMPLETED`` can no longer overtake its task's patches.

        This returns once the message is queued, not once it is sent: the processor
        may itself wait on the message loop (shrinking a patch value can shelve over
        the socket, and the reply arrives through :meth:`process`), so nothing the
        message loop waits for may wait on the processor.

        A task's reports enter its gate first: once its end was reported, further
        reports are dropped, and reporting the end closes the gate (waiting for the
        state changes the task is making right now, so they are queued before it).

        Before the queue exists (before activation) and after teardown, messages go
        straight to the transport.
        """
        self._note_report(message)
        gate = self._gate_of(message)
        if gate is not None:
            if isinstance(message, messages.TERMINAL_REPORTS):
                if gate.closed:
                    logger.debug(
                        "Dropping a second end of task %s: %s", message.task, message
                    )
                    return
                gate.close()
                self._settle_states(message.task)
            elif not gate.enter():
                logger.debug("Dropping a report after the end of its task: %s", message)
                return
            else:
                try:
                    queued = self._enqueue(message)
                finally:
                    gate.leave()
                if queued:
                    await asyncio.sleep(0)  # let the processor keep up
                else:
                    await self._aemit(message)
                return

        if self._enqueue(message):
            await asyncio.sleep(0)  # let the processor keep up
        else:
            await self._aemit(message)

    def _settle_states(self, task: str) -> None:
        """Report what ``task``, which just ended, left within a ``Tolerance``."""
        if self._event_queue is not None:
            for state in self.states.values():
                settle(state, task)

    def _gate_of(self, message: messages.FromAgentMessage) -> TaskGate | None:
        """The gate a report has to pass: its task's, for task reports."""
        if not isinstance(message, messages.FromAgentEvent):
            return None
        task = getattr(message, "task", None)
        return self._task_gates.get(task) if task is not None else None

    def _enqueue(self, message: messages.FromAgentMessage) -> bool:
        """Put a message on the ordered queue; ``False`` when it has to be sent directly."""
        queue = self._event_queue
        if queue is None or self._on_processor():
            return False
        queue.async_q.put_nowait(QueuedMessage(message=message))
        return True

    def _action_key_for(self, message: messages.Message) -> str | None:
        """The action key of the (still managed) task a message belongs to."""
        task = task_of(message)
        if task is None:
            return None
        assignment = self.managed_assignments.get(task)
        if assignment is None:
            return None
        return assignment.interface or assignment.action or assignment.task

    async def _aemit(self, message: messages.FromAgentMessage) -> None:
        """Number, record and hand on one message: the single ordered step.

        Numbered messages get their ``pos`` and (a task's) ``task_step``, under the journal's numbering, in
        the order they are handed on. A runtime whose backend confirms durability
        retains what it must re-send until then (:meth:`_retain_emitted`; rekuest's
        socket agent keeps every numbered frame until a ``JournalAck`` covers it).
        The journal decides what is numbered (a probe's reports are not).
        """
        entry = self._journal.append(message, self._action_key_for(message))
        if entry is not None and self.stamps_frames:
            message = message.model_copy(
                update={
                    "pos": entry.pos,
                    "journal_session": entry.session_id,
                    "agent_ts": entry.event_time / 1000,
                    "task_step": entry.step,
                }
            )
        self._retain_emitted(message, entry)
        await self._adeliver(message, entry)
        if self.task_listener is not None:
            event = self._task_event_of(message)
            if event is not None:
                await self._anotify_task(event)
        if isinstance(message, messages.TERMINAL_REPORTS):
            # The task is done, so it is no longer running on any actor, and no
            # longer an assignment this agent is managing. Nothing used to pop
            # ``managed_assignments``: it grew without bound, and kept answering
            # backend liveness inquiries about work that had already finished.
            #
            # Pruned only *after* the send: transports may route the message by
            # looking the assignment up (the FastAPI transport resolves the
            # websocket action key from ``managed_assignments``), and pruning
            # first made every terminal event unroutable, so websocket clients saw
            # PROGRESS/YIELD but never COMPLETED or ERROR.
            self.running_assignments.pop(message.task, None)
            self.managed_assignments.pop(message.task, None)
            self._task_reports.pop(message.task, None)
            self._drop_probe_values(message.task)
            self._task_ended(message.task)
            self._finished_tasks[message.task] = None
            while len(self._finished_tasks) > _FINISHED_TASKS_REMEMBERED:
                forgotten = next(iter(self._finished_tasks))
                self._finished_tasks.pop(forgotten)
                self._task_gates.pop(forgotten, None)

    def _task_ended(self, task: str) -> None:
        """A task this agent ran reported its end: forget what was kept for it. Nothing in the core."""

    def _retain_emitted(
        self, message: messages.FromAgentMessage, entry: JournalEntry | None
    ) -> None:
        """Keep an emitted message until its runtime's backend confirms it.

        Nothing to keep in the core: a runtime whose backend acknowledges durability
        (rekuest's socket agent: ``JournalAck``) overrides this.
        """

    async def _adeliver(
        self, message: messages.FromAgentMessage, entry: JournalEntry | None
    ) -> None:
        """Hand one numbered message to where it goes."""
        if isinstance(message, messages.StateUpdate):
            await self.apublish_update(message, entry)
        elif isinstance(message, messages.StateSnapshot):
            await self.apublish_snapshot(message, entry)
        elif isinstance(message, messages.SessionInit):
            await self.apublish_session_init(message, entry)
        else:
            await self._asend_out(message, entry)

    async def _asend_out(
        self, message: messages.FromAgentMessage, entry: JournalEntry | None = None
    ) -> None:
        """Put one message on the transport."""
        await self.transport.asend(message)

    async def asend(self, actor: "Actor", message: messages.FromAgentMessage) -> None:
        """Sends a message to the actor. This is used for sending messages to the
        agent from the actor. The agent will then send the message to the transport.
        """
        logger.debug(
            f"Agent forwarding {message.id} from actor {actor.__class__.__name__}"
        )
        await self._adispatch(message)

    async def ashrink_state(self, interface: str, state: AnyState) -> Any:  # noqa: ANN401
        """Shrink a state value to its registered schema. Called as the agent starts."""
        if interface not in self._interface_stateschema_input_map:
            raise AgentException(f"State {interface} not found in agent {self.name}")

        schema = self._interface_stateschema_input_map[interface]
        structure_registry = self.get_structure_registry_for_interface(interface)

        # Shrink the value to the schema
        shrinked_state = await ashrink_state(
            state,
            schema,
            structure_reg=structure_registry,
            shelver=self,
        )
        return shrinked_state

    async def ainit_states(self, hook_return: StartupHookReturns) -> None:
        """Initialize the state of the agent. This will be called when the agent starts"""

        state_schemas = self._collected_state_schemas
        missing_initializers = sorted(
            interface
            for interface in state_schemas
            if interface not in hook_return.states
        )
        if missing_initializers:
            missing_states = ", ".join(missing_initializers)
            raise AgentException(
                "Registered states are missing initialization values from startup hooks: "
                f"{missing_states}"
            )

        # What changes from the moment a state is adopted is not in the baseline: it is
        # held until the baseline is on its way, and follows it.
        self._held_updates = []
        self._stale_fields.clear()
        try:
            for interface, startup_value in hook_return.states.items():
                await self._ainit_state(interface, startup_value)
            published = self._publish_baseline()
        finally:
            with self._held_updates_lock:
                held, self._held_updates = self._held_updates, None
                if self._event_queue is not None:
                    for update in held:
                        self._event_queue.sync_q.put(update)
        await published

    async def _ainit_state(self, interface: str, startup_value: AnyState) -> None:
        # A startup hook returns a plain instance; it becomes evented here,
        # with this app's rules for the state, and its patches come to this
        # agent from now on. A change made outside a task (a hook) holds no
        # locks.
        declaration = self.app_registry.structure_registry.state_for(
            self.app_registry.state_interface_classes[interface]
        )
        startup_value = evented(startup_value, declaration)
        if config_of(startup_value) is None:
            logger.warning(
                "State %s is a %s, not a dataclass: what changes in it is not reported",
                interface,
                type(startup_value).__name__,
            )
        self.states[interface] = startup_value

        # Set the state schema that is needed to shrink the state
        self._interface_stateschema_input_map[interface] = (
            self._collected_state_schemas[interface]
        )
        baseline = adopt(startup_value, self)
        self._current_shrunk_states[interface] = _as_sent(
            await self.ashrink_state(interface=interface, state=baseline)
        )

    def _publish_baseline(self) -> Awaitable[None]:
        """Say what the states start from; the result is done once it is sent."""
        # The first thing the backend hears about this run is SessionInit: it opens the
        # session row and records these snapshots as its baseline. Sending a StateSnapshot
        # here instead (as this used to) left the session uninitialised — the backend
        # accepted the snapshot but never learned a session had started.
        session_init = messages.SessionInit(
            session_id=self.current_session,
            states={
                interface: copy.deepcopy(shrunk_state)
                for interface, shrunk_state in self._current_shrunk_states.items()
            },
        )
        logger.debug("Publishing session init: %s ", session_init)
        # Through the ordered queue: it starts the journal's session (pos 1). Waited
        # for (activation is not awaited by the message loop, so this cannot wait on
        # itself), so a baseline that cannot be published fails the start.
        queue = self._event_queue
        if queue is None:
            return self._aemit(session_init)
        waiter: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        queue.async_q.put_nowait(QueuedMessage(message=session_init, waiter=waiter))
        return waiter

    async def apublish_session_init(
        self, session_init: messages.SessionInit, entry: JournalEntry | None = None
    ) -> None:
        """Announce a new session, with the state snapshots it starts from."""
        await self._asend_out(session_init, entry)
        logger.debug("Published session init %s", session_init)

    async def apublish_update(
        self, update: messages.StateUpdate, entry: JournalEntry | None = None
    ) -> None:
        """Publish a state update to whoever follows this agent's states."""
        await self._asend_out(update, entry)
        logger.debug("Published update %s", update)

    async def apublish_snapshot(
        self, snapshot: messages.StateSnapshot, entry: JournalEntry | None = None
    ) -> None:
        """Publish a full state snapshot over the socket."""
        await self._asend_out(snapshot, entry)
        logger.debug("Published snapshot %s", snapshot)

    async def aget_context(self, context: str) -> Any:  # noqa: ANN401
        """Get a context from the agent. This is used to get contexts from the
        agent from the actor."""
        if context not in self.contexts:
            raise AgentException(f"Context {context} not found in agent {self.name}")
        return self.contexts[context]

    async def aget_bound_app(self) -> BoundApp | None:
        """Get the app this agent is bound to, or ``None`` when it runs on its own."""
        return self.bound_app

    def _bound_app_kwargs(self, hook: Any) -> dict[str, Any]:  # noqa: ANN401
        """``bound_app=`` for hooks that accept it; nothing for hook classes written
        against the bare protocols, which are called exactly as before."""
        if getattr(hook, "takes_bound_app", False):
            return {"bound_app": self.bound_app}
        return {}

    async def aload_previous_states(self) -> dict[str, Any]:
        """What an earlier run persisted, shrunk, by state. Nothing in the core: a runtime
        that keeps it (rekuest's socket agent) overrides this."""
        return {}

    async def _aprevious_state_kwargs(self, hook: Any) -> dict[str, Any]:  # noqa: ANN401
        """``previous_states=`` for a hook that asks for an earlier run's state.

        Expanded here, outside the hook's own time budget. A state that cannot be brought
        back is ``None`` (a structure gone from its server, say): the hook handles ``None``
        anyway, as a first run has no old state.
        """
        wanted = getattr(hook, "previous_state_variables", None)
        if not wanted:
            return {}
        stored = await self.aload_previous_states()
        previous: dict[str, Any] = {}
        for interface in set(wanted.values()):
            if interface in stored:
                previous[interface] = await self._aexpand_previous_state(
                    interface, stored[interface]
                )
        return {"previous_states": previous}

    async def _aexpand_previous_state(self, interface: str, shrunk: Any) -> Any:  # noqa: ANN401
        try:
            return await asyncio.wait_for(
                aexpand_state(
                    self.app_registry.state_interface_classes[interface],
                    shrunk,
                    self._collected_state_schemas[interface],
                    self.get_structure_registry_for_interface(interface),
                ),
                timeout=PREVIOUS_STATE_TIMEOUT,
            )
        except Exception:  # noqa: BLE001 — never a failed start
            logger.warning(
                "Could not restore the persisted state %s; starting without it",
                interface,
                exc_info=True,
            )
            return None

    async def arun_background(self) -> None:
        """Run the background tasks. This will be called when the agent starts."""

        for name, worker in self._collected_background_workers.items():
            missing = self._unprovided_contexts(worker)
            if missing:
                logger.info(
                    "Background worker %s not started: no startup hook provided %s",
                    name,
                    ", ".join(missing),
                )
                continue
            task = asyncio.create_task(
                worker.arun(
                    self,
                    contexts=self.contexts,
                    states=self.states,
                    app_context=self._app_context,
                    **self._bound_app_kwargs(worker),
                ),
            )
            task.add_done_callback(
                lambda task, name=name: self._on_background_done(name, task)
            )
            self._background_tasks[name] = task

    def _unprovided_contexts(self, hook: object) -> list[str]:
        """The contexts ``hook`` takes that no startup hook provided (it returned ``None``)."""
        variables = getattr(hook, "context_variables", None)
        wanted = getattr(variables, "context_variables", None) or {}
        return [
            interface for interface in wanted.values() if interface not in self.contexts
        ]

    def _on_background_done(self, name: str, task: "asyncio.Task[None]") -> None:
        """Done-callback for background worker tasks. Removes the task from the
        registry and logs any genuine failure (ignoring cancellation)."""
        self._background_tasks.pop(name, None)
        if task.cancelled():
            return
        exception = task.exception()
        if exception is not None:
            logger.error("Worker %s failed with exception: %s", name, exception)

    async def astop_background(self) -> None:
        """Stop the background tasks. This will be called when the agent stops."""
        for _, task in self._background_tasks.items():
            task.cancel()

        try:
            await asyncio.gather(
                *self._background_tasks.values(), return_exceptions=True
            )
        except asyncio.CancelledError:
            pass

    async def arun_startup_hooks(
        self, app_context: AppContext | None = None
    ) -> StartupHookReturns:
        """Run all startup hooks collected from the app registry.

        Returns:
            StartupHookReturns: The combined states and contexts from all hooks.
        """
        from arkitekt_spec.declare.agents.hooks.errors import StartupHookError

        states: dict[str, Any] = {}
        contexts: dict[str, Any] = {}

        for key, hook in self._collected_startup_hooks.items():
            try:
                previous = await self._aprevious_state_kwargs(hook)
                if hasattr(hook, "afinish"):
                    self._entered_lifecycles.append(hook)
                answer = await asyncio.wait_for(
                    hook.arun(
                        app_context=app_context,
                        **self._bound_app_kwargs(hook),
                        **previous,
                    ),
                    timeout=20,
                )
                for i in answer.states:
                    if i in states:
                        raise StartupHookError(f"State {i} already defined")
                    states[i] = answer.states[i]

                for i in answer.contexts:
                    if i in contexts:
                        raise StartupHookError(f"Context {i} already defined")
                    contexts[i] = answer.contexts[i]

            except Exception as e:
                raise StartupHookError(f"Startup hook {key} failed") from e

        return StartupHookReturns(states=states, contexts=contexts)

    async def arun_shutdown_hooks(self) -> None:
        """Run all shutdown hooks collected from the app registry.

        Runs in the reverse of the registration order, so teardown unwinds what
        startup set up. Only runs for an agent that got as far as its startup
        hooks, and only once per start. A hook that fails or times out is logged
        and the remaining hooks still run: teardown must never fail because of a
        shutdown hook.
        """
        from arkitekt_spec.declare.agents.hooks.errors import ShutdownHookError

        if not self._ran_startup_hooks:
            return
        self._ran_startup_hooks = False

        with self._in_lifecycle(SHUTDOWN):
            for key, hook in reversed(list(self._collected_shutdown_hooks.items())):
                missing = self._unprovided_contexts(hook)
                if missing:
                    logger.info(
                        "Shutdown hook %s not run: no startup hook provided %s",
                        key,
                        ", ".join(missing),
                    )
                    continue
                try:
                    await asyncio.wait_for(
                        hook.arun(
                            agent=self,
                            contexts=self.contexts,
                            states=self.states,
                            app_context=self._app_context,
                            **self._bound_app_kwargs(hook),
                        ),
                        timeout=self.shutdown_hook_timeout,
                    )
                except Exception as e:
                    hook_error = ShutdownHookError(f"Shutdown hook {key} failed")
                    hook_error.__cause__ = e
                    logger.error(hook_error, exc_info=hook_error)

            # After the shutdown hooks: they may take what these set up.
            await self._afinish_lifecycles()

    async def _afinish_lifecycles(self) -> None:
        """Run what follows each lifecycle hook's yield, the last one entered first.

        Like a shutdown hook, one that fails or times out is logged, and the rest still run.
        """
        from arkitekt_spec.declare.agents.hooks.errors import ShutdownHookError

        entered, self._entered_lifecycles = self._entered_lifecycles, []
        for hook in reversed(entered):
            try:
                await asyncio.wait_for(
                    hook.afinish(), timeout=self.shutdown_hook_timeout
                )
            except Exception as e:
                hook_error = ShutdownHookError(
                    f"Lifecycle hook {hook.func.__name__} failed"
                )
                hook_error.__cause__ = e
                logger.error(hook_error, exc_info=hook_error)

    @property
    def registered_agent_id(self) -> str | None:
        """The id this agent's backend assigned it, once registered.

        ``None`` before the backend has acknowledged the agent, and for a backend that
        assigns none.
        """
        return self.backend.registered_agent_id

    @property
    def app_context(self) -> AppContext | None:
        """What the run handed this agent as its app context (``run(context=...)``)."""
        return self._app_context

    async def astart(self, app_context: AppContext | None = None) -> None:
        """What happens before the socket opens: read the registry, mint the session.

        The rest of starting -- hooks, states, background work -- is :meth:`aactivate`,
        which runs once the backend has acknowledged the agent, because it may need the
        socket (what a startup hook shelves goes over it).

        Raises:
            AppContextError: If ``app_context`` is not what the registry declared
                (missing, of another class, or given to an app that declares none).
        """
        # First: a wrong context must never reach a hook or an action.
        self.app_registry.require_app_context(app_context, whose="This app")
        # Remembered here (not only in aconnect) so background workers started by
        # this method can be handed the app context they were declared against.
        self._app_context = app_context
        # Collect state schemas, startup hooks and background workers from the app registry
        self.collect_from_registry()
        self.current_session = await self._acreate_session()

    async def aactivate(self, app_context: AppContext | None = None) -> None:
        """Run the startup hooks, initialize the states and start the background work.

        Runs after ``Init``: the agent is registered and its socket answers.
        """
        # A state is built unrestricted by its startup hook; adopting it (in
        # ainit_states) is what makes later changes need their locks.
        try:
            hook_return = await self.arun_startup_hooks(app_context=app_context)
        except BaseException:
            # No shutdown hook runs for a start that failed here, but the lifecycle
            # hooks before the failing one are entered.
            await self._afinish_lifecycles()
            raise
        # From here on the app has set up resources, so teardown owes it the
        # shutdown hooks (even if the rest of the startup fails).
        self._ran_startup_hooks = True

        # The ordered queue runs before the states are initialized: the session
        # baseline they announce is the journal's first entry.
        self.global_revision = 0
        self._event_queue = janus.Queue()
        self._patch_processor_task = asyncio.create_task(self.apatch_event_loop())
        self._patch_processor_task.add_done_callback(
            lambda x: (
                logger.error(f"Patch processor task failed: {x.exception()}")
                if not x.cancelled() and x.exception() is not None
                else None
            )
        )
        await self.ainit_states(hook_return=hook_return)

        for context_key, context_value in hook_return.contexts.items():
            self.contexts[context_key] = context_value

        await self.arun_background()

    async def aspawn_actor_from_assign(self, assign: messages.Assign) -> Actor:
        """Spawns an Actor from a Assign.

        Actors are spawned on assign rather than up front, because some are meta actors
        that are not registered ahead of time but created on demand from the assign.
        """

        try:
            actor_builder = self._actor_builders.get(assign.interface)
            if actor_builder is None:
                actor_builder = actor_builder_for(self.app_registry, assign.interface)
                self._actor_builders[assign.interface] = actor_builder
        except KeyError as e:
            raise ProvisionException(
                f"No actor builder found for interface {assign.interface} in agent {self.name}"
            ) from e

        actor = actor_builder(agent=self)

        self.managed_actors[assign.interface] = actor
        self.managed_assignments[assign.task] = assign

        return actor

    async def _aawait_on_loop(self, awaitable: Awaitable[T]) -> T:
        """Await something the running message loop will resolve; fail if the loop ends first.

        The consumer task started by ``aconnect`` delivers ``Init`` and every reply the
        activation waits on. If it ends before ``awaitable`` completes -- the stream
        closed, or it raised (kicked, a protocol error) -- that is what the caller learns,
        so ``aconnect`` never reports a connection that does not exist.
        """
        consume_task = self._consume_task
        assert consume_task is not None, "the consumer task must run first"
        waiter = asyncio.ensure_future(awaitable)
        try:
            done, _ = await asyncio.wait(
                {waiter, consume_task}, return_when=asyncio.FIRST_COMPLETED
            )
        except asyncio.CancelledError:
            waiter.cancel()
            raise
        if waiter in done:
            return waiter.result()
        waiter.cancel()
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await waiter
        if not consume_task.cancelled() and consume_task.exception() is not None:
            raise consume_task.exception()  # type: ignore[misc]
        raise AgentException(
            "The transport closed before the server acknowledged the agent"
        )

    async def _await_acknowledged(self) -> None:
        """Wait until the server has acknowledged the agent (an ``Init`` arrived).

        Subclasses whose transport has no acknowledgement handshake (e.g. the
        server-side FastAPI transport) override this.
        """
        await self._aawait_on_loop(self._connected_event.wait())

    async def aget_handshake_params(self) -> HandshakeParams:
        """Supply the agent-owned half of registering a connection.

        Called by the transport once per connect attempt, which is what lets a reconnect
        carry the *current* session id rather than one captured at build time. The
        declaration goes with it: registering is implementing, so ``Register`` carries
        what this agent offers and its definition hash (the backend skips the
        reconciliation when it already holds that hash).
        """
        # As it is registered: a blok declared as its source goes without the ``self``
        # dependency the registry built to check it, which the server works out itself.
        agent_input = self.app_registry.to_registered_agent_input(
            name=self.name, description=self.description
        )
        # ``by_alias=False``: the aliases on the generated input models are the
        # *GraphQL* wire spelling (``portGroups``), and this is not GraphQL. The
        # socket's own models -- the backend's ``rekuest_core.inputs.models`` --
        # are spelled in snake_case and forbid extras, so an aliased dump is
        # refused field by field at registration.
        declaration = messages.AgentDeclaration(
            hash=await self.aget_hash(),
            **agent_input.model_dump(mode="json", by_alias=False, exclude_unset=True),
        )
        return HandshakeParams(
            force=self.force,
            session_id=self.current_session,
            declaration=declaration,
            supervisor=self.supervisor,
            features=[messages.FEATURE_STATE_REQUIRES, messages.FEATURE_LOCKS],
            hardware=await asyncio.to_thread(detect_hardware),
            tasks=self.known_tasks(),
        )

    async def _aconnect_sequence(self, context: AppContext | None = None) -> None:
        """The startup + transport-open + acknowledge + activate sequence, unbounded.

        Each phase is logged so that a stall (when ``aconnect`` wraps this in a
        timeout) points to the exact phase that hung. The message consumer starts as
        soon as the transport is open: ``Init`` and the replies activation waits on
        (a shelved startup state) are delivered by it.
        """
        logger.debug("aconnect: running astart")
        await self.astart(app_context=context)
        logger.debug("aconnect: opening transport")
        self._provider_ready = False
        # Installed before the socket opens so the very first Register carries the
        # session id and the declaration, not just the ones after a reconnect, and so
        # a drop during the very first connection already reaches the disconnect watchdog.
        self.transport.set_transport_host(self)
        self._receiver = self.transport.areceive().__aiter__()
        await self.transport.aconnect()
        self._consume_task = asyncio.create_task(self._aconsume_messages())
        logger.debug("aconnect: awaiting acknowledgement")
        await self._await_acknowledged()
        logger.debug("aconnect: activating")
        await self._aawait_on_loop(self.aactivate(app_context=context))
        await self._arelease_held_provider_messages()
        logger.info("Agent connected, registered and started")

    async def aconnect(
        self,
        context: AppContext | None = None,
        timeout: float | None = None,
    ) -> None:
        """Starts the agent and connects to the transport.

        This runs the startup phase, opens the transport (the ``Register`` carries the
        agent's declaration), waits for the server to acknowledge and thereby register
        the agent (an ``Init`` message), and activates it. The message consumer is left
        running so that ``aloop`` can adopt it.

        The whole sequence (including ``astart``) is bounded by ``timeout``: if it
        does not complete within that many seconds, ``asyncio.TimeoutError`` is
        raised and the agent is torn down.
        """
        self._app_context = context
        self._torn_down = False

        try:
            sequence = self._aconnect_sequence(context=context)
            if timeout is not None:
                await asyncio.wait_for(sequence, timeout)
            else:
                await sequence
        except BaseException:
            # Re-raised below: whoever connects reports it, once.
            logger.debug("Agent failed to connect", exc_info=True)
            await self.atear_down()
            raise

    async def _aconsume_messages(self) -> None:
        """Resume the transport stream and process every message it yields."""
        assert self._receiver is not None, "aconnect() must run before aloop()"
        async for message in self._receiver:
            await self.process(message)

    async def aloop(self) -> None:
        """Async loop that processes messages after the agent has connected.

        The transport stream is consumed in a dedicated child task. This keeps
        cancellation responsive: some streams (e.g. a websocket mid-close) do not
        promptly honour cancellation, which would otherwise leave ``aloop`` stuck
        in the "cancelling" state forever and never run teardown. On cancellation
        we cancel the consumer, wait for it only up to ``cancel_grace_period``,
        and then always tear down.
        """
        self.running = True
        consume_task = self._consume_task
        if consume_task is None:
            raise AgentException("aconnect() must run before aloop()")
        try:
            # Shield so that cancelling ``aloop`` returns control here immediately
            # instead of blocking on ``consume_task`` (which may be stuck unwinding
            # a stream that ignores cancellation). We then stop it with a bound.
            await asyncio.shield(consume_task)
        except asyncio.CancelledError:
            logger.info(f"Provisioning task cancelled. We are running {self.transport}")
            self.running = False
            await self._astop_consume_task(consume_task)
            await self.atear_down()
            raise
        except Exception as e:
            logger.error(f"Error in agent loop: {str(e)}")
            self.running = False
            await self._astop_consume_task(consume_task)
            await self.atear_down()
            raise
        else:
            # The stream ended on its own (the connection closed for good).
            logger.info("Agent message stream ended")
            self.running = False
            await self.atear_down()

    async def _astop_consume_task(self, consume_task: "asyncio.Task[None]") -> None:
        """Stop the message-consumer task, bounded by ``cancel_grace_period``.

        The transport is deliberately left connected: teardown still publishes
        (shutdown hooks, final state patches), and those messages need a live
        socket. ``atear_down`` disconnects at the end, once everything is out.

        Only if the consumer refuses to unwind do we disconnect early to release a
        stream that ignores cancellation, so teardown can never hang on it.
        """
        if consume_task.done():
            return
        consume_task.cancel()
        try:
            await asyncio.wait_for(
                asyncio.shield(consume_task), timeout=self.cancel_grace_period
            )
            return
        except (TimeoutError, asyncio.CancelledError):
            pass
        except Exception:
            logger.warning("Message consumer errored during shutdown", exc_info=True)
            return

        if consume_task.done():
            return

        logger.warning(
            "Message consumer did not unwind in time; disconnecting the transport to "
            "release it. Messages queued during teardown may be lost."
        )
        try:
            await self.transport.adisconnect()
        except Exception:
            logger.warning("Transport disconnect during shutdown failed", exc_info=True)
        try:
            await asyncio.wait_for(
                asyncio.shield(consume_task), timeout=self.cancel_grace_period
            )
        except (TimeoutError, asyncio.CancelledError):
            pass
        except Exception:
            logger.warning("Message consumer errored during shutdown", exc_info=True)

    async def aprovide(self, context: AppContext | None = None) -> None:
        """Provides the agent.

        This starts the agent, connects to the transport, and then listens for
        messages from the transport. It is simply ``aconnect`` followed by
        ``aloop``. Each of the two tears the agent down itself when it is stopped.
        """
        logger.info("Launching provisioning task.")
        await self.aconnect(context=context)
        await self.aloop()

    async def __aenter__(self: _BaseAgentT) -> _BaseAgentT:
        """Enter the agent context manager. This is used to enter the agent

        context manager and start the agent. The agent will then start the
        transport and start listening for messages from the transport.
        """

        await self.transport.__aenter__()
        return self

    async def __aexit__(
        self,
        exc_type: type | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        """Exit the agent.

        This method is called when the agent is exited. It is responsible for
        tearing down the agent and all the actors that are spawned from it.

        Args:
            exc_type (Optional[type]): The type of the exception
            exc_val (Optional[Exception]): The exception value
            exc_tb (Optional[type]): The traceback

        """
        await self.atear_down()
        await self.transport.__aexit__(exc_type, exc_val, exc_tb)
