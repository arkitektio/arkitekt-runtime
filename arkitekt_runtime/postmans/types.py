"""Postman types"""

from collections.abc import AsyncGenerator, Sequence
from types import TracebackType
from typing import (
    Any,
    Protocol,
    runtime_checkable,
)

from arkitekt_spec.declare.task import AssignPrompt, HookInput, StateRequirement
from arkitekt_spec.scalars import ID

from arkitekt_runtime.types import TaskEventKind, TaskPolicy


@runtime_checkable
class TaskEventLike(Protocol):
    """The parts of a task event that the call machinery actually reads.

    ``rekuest.calls._astream_raw`` only ever looks at ``.kind`` (compared against
    :class:`TaskEventKind`), ``.returns`` and ``.message``. Typing :meth:`Postman.aassign`
    against this instead of the concrete GraphQL ``TaskEventChange`` is what lets the
    agent-as-caller postman — which yields a lightweight
    :class:`~rekuest.agents.caller.CallerTaskEvent` adapter — genuinely satisfy
    :class:`Postman`.
    """

    @property
    def kind(self) -> TaskEventKind:
        """Which kind of event this is."""
        ...

    @property
    def returns(self) -> dict[str, Any] | None:
        """The yielded values, on a YIELD event."""
        ...

    @property
    def message(self) -> str | None:
        """The error message, on a FAILED or CRITICAL event."""
        ...


@runtime_checkable
class ReplaysCalls(Protocol):
    """A postman that holds a resumed workflow to the calls its earlier run made."""

    def begin_replay(
        self, parent: str, calls: Sequence[str], code_changed: bool = False
    ) -> None:
        """A resumed run of ``parent`` begins: these are the call keys it must make again."""
        ...

    def unclaimed_calls(self, parent: str) -> list[str]:
        """The recorded call keys the resumed run of ``parent`` has not made again."""
        ...


@runtime_checkable
class OrdersCalls(Protocol):
    """A postman that keys a parent's calls in the order they were made, not the order
    their arguments finished serializing in."""

    def reserve_call(self, parent: str) -> int:
        """Take the next place among ``parent``'s calls. Before anything is awaited."""
        ...

    def release_call(self, parent: str, ticket: int) -> None:
        """Give a place up (the call was keyed, or never got that far). Idempotent."""
        ...


@runtime_checkable
class Postman(Protocol):
    """Postman

    Postmans allow to wrap the async logic of the rekuest-server and

    """

    @property
    def connected(self) -> bool:
        """Whether the postman can currently originate work.

        Declared as a property, not an attribute: a mutable protocol attribute is
        invariant, so an implementation exposing this as a read-only property would not
        satisfy it.
        """
        ...

    def aassign(
        self,
        *,
        args: dict[str, Any],
        capture: bool = False,
        ephemeral: bool = False,
        reference: str | None = None,
        hooks: Sequence[HookInput] | None = None,
        action: ID | None = None,
        implementation: ID | None = None,
        agent: ID | None = None,
        parent: ID | None = None,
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
        balance: str | None = None,
    ) -> AsyncGenerator[TaskEventLike, None]:
        """Originate a task and stream its events.

        The call is described by its parameters rather than by a pre-built payload:
        the two transports that can originate work no longer share one. A GraphQL
        assign creates a *root* task (the backend dropped ``parent``/``dependency``/
        ``method`` from ``AssignInput``), while the agent socket carries the full tree
        (``messages.AssignRequest``) — so each postman builds its own wire model from
        these arguments, and neither has to know about the other's.

        Implementations may accept additional keyword arguments for whatever else
        their transport can express, such as ``dependencies`` for a root call. Those are
        deliberately not part of the protocol: nothing routes through it generically
        needs them, and requiring them would force every postman to model fields its
        transport does not have.

        Args:
            args: The task arguments (ports -> values).
            capture: Whether to run the task in debug capture mode.
            ephemeral: Whether the server drops the task, and what it calls, a while
                after it ended. Passed only when set.
            reference: Caller-supplied idempotency key, stable across resends of the
                same logical call. Minted by the postman when omitted.
            hooks: Lifecycle hooks to attach to the task.
            action: The action ID to assign to.
            implementation: The implementation ID to assign to directly.
            agent: The agent ID the ``action`` is to run on, rather than on whichever
                agent of it is free. A stateful action needs one (or an
                ``implementation``, which names its agent already).
            parent: The parent task ID, for a call made from inside a running task.
                Only the agent socket can express this.
            dependency: The dependency key to resolve, when running inside a resolved
                task. Only the agent socket can express this.
            method: The dependency method to assign. Only the agent socket can
                express this.
            escalate_to_interrupt: When the assign stream is cancelled, escalate to a
                forceful interrupt if the graceful cancel is not confirmed within the
                cancel timeout.
            cancel_timeout: Per-call override (seconds) for how long to await the
                cancel/interrupt confirmation. Falls back to the postman's default
                when ``None``.
            call_key: What the parent calls this child, which a resuming workflow finds
                it again by. Only the agent socket can express this; it derives one
                when ``None``.
            prompt: Why the caller wants the child run, shown to the person who
                approves it: unless the run is in auto-mode the server holds a child
                until someone does. Only the agent socket can express this; a root is
                never held.
            policy: Whether the work agents ask for under a root waits for a person
                (ASK, the server's default) or runs at once (AUTO, auto-mode). Only a
                root takes one; a child inherits its parent's, whatever it asks for.
            state_requires: What the agent's state must hold for the task to run. The
                agent tests it with the task's locks held; a mismatch ends the task
                FAILED with code ``STATE_PRECONDITION`` before anything ran. Both
                transports carry it; the server refuses it for an agent that does not
                say it tests them.
            on_lost: What becomes of the task should its agent be lost while it runs:
                ``"FAIL"`` (it ends lost), ``"RESUME"`` (a workflow goes on from what it
                recorded) or ``"RESTART"`` (anything else is run again from the start:
                that a repeat is fine is the caller's judgement). Left out, a workflow
                resumes and anything else ends lost.
            max_resumes: How often the task may be sent again (resumed or restarted)
                before it ends lost after all. Left out, the server's own limit applies;
                ``0`` is "never", the same as ``on_lost="FAIL"``.
            inquire_after: Seconds of silence from the task after which the call asks
                its agent whether it is still on it, and again after every further such
                silence. Asking changes nothing, with one exception: an agent that no
                longer knows the task has lost it, and the call ends with
                :class:`AgentLost`. ``None`` is the postman's default; ``0`` never asks.
            balance: Which agent runs it when several could: ``"LEAST_BUSY"``,
                ``"ROUND_ROBIN"`` or ``"RANDOM"``. Left out, the least busy.

        Raises:
            RootOnlyAssignError: By a root-only transport, if ``parent``,
                ``dependency`` or ``method`` is set.
        """
        ...

    async def __aenter__(self) -> "Postman":
        """Enter"""
        ...

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        """Exit"""
        pass
