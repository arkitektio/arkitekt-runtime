"""Calling something, described by ids rather than by fetched models.

This is the half of the call surface that needs no GraphQL: a target is an id,
the postman is handed in, and nothing here knows what an ``Action`` or an
``Implementation`` is. The agent runtime calls through here -- dependency method
calls in particular, which never have a fetched target to begin with.

The other half, which resolves a fetched ``Action``/``Implementation`` into
those ids, is :mod:`rekuest.invoke`. Keeping them apart is what lets
``agents.hooks.startup`` and ``actors.dependency`` import a call helper without
dragging the generated client surface into the agnostic runtime.
"""

import uuid
from collections.abc import AsyncGenerator
from typing import Any

from arkitekt_spec.actions import DefinitionInput
from arkitekt_spec.declare.definition.policy import CallPolicy
from arkitekt_spec.declare.errors import (
    AgentLost,
    CriticalCallError,
    DeniedError,
    failed_call,
)
from arkitekt_spec.declare.structures.registry import StructureRegistry
from arkitekt_spec.declare.task import AssignPrompt, StateRequirement
from arkitekt_spec.scalars import ID, coerce_id
from koil import unkoil, unkoil_gen

from arkitekt_runtime.messages import Assign, JSONSerializable
from arkitekt_runtime.postmans.types import OrdersCalls, Postman
from arkitekt_runtime.structures.serialization.actor import (
    aexpand_actor_returns,
    ashrink_actor_args,
)
from arkitekt_runtime.types import (
    HookInput,
    ResolvedDependencyInput,
    TaskEventKind,
    TaskPolicy,
)

__all__: list[str] = []


def ensure_return_as_tuple(value: Any) -> tuple[Any]:  # noqa: ANN401
    """Ensure that the value is a list."""
    if value is None:
        return tuple()
    if isinstance(value, tuple):
        return value  # type: ignore
    return tuple([value])


def _resolve_parent(parent: Assign | None) -> ID | None:
    """The parent task id to attach this call to, as the socket wants it.

    Only what the caller passed: a :class:`~arkitekt_runtime.task.Task` passes its own assignment.
    """
    return coerce_id(parent.task) if parent is not None else None


def reserve_call(postman: Postman, parent: Assign | None) -> int | None:
    """A child call's place among its parent's calls, taken before anything is awaited.

    Call keys count how often a parent made a call; taken here, that count follows the
    order the calls were made in, whatever their arguments take to serialize.
    """
    if parent is None or not isinstance(postman, OrdersCalls):
        return None
    return postman.reserve_call(str(parent.task))


def release_call(postman: Postman, parent: Assign | None, ticket: int | None) -> None:
    """Give the place up: the call was keyed, or failed before it was."""
    if ticket is not None and parent is not None and isinstance(postman, OrdersCalls):
        postman.release_call(str(parent.task), ticket)


async def _astream_raw(  # noqa: PLR0913 - the call description, mirrored from the protocol
    postman: Postman,
    *,
    args: dict[str, Any] | None = None,
    reference: str | None = None,
    hooks: list[HookInput] | None = None,
    capture: bool = False,
    ephemeral: bool = False,
    action_id: ID | None = None,
    implementation_id: ID | None = None,
    agent_id: ID | None = None,
    parent: ID | None = None,
    dependency: ID | None = None,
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
    ticket: int | None = None,
    dependencies: "tuple[ResolvedDependencyInput, ...] | None" = None,
) -> AsyncGenerator[Any, None]:
    """Stream the YIELD payloads of a task, returning on DONE.

    The call is described by its arguments rather than by a pre-built payload: the
    GraphQL postman and the agent postman no longer share one (see
    :meth:`rekuest.postmans.types.Postman.aassign`), so each builds its own.

    ``agent_id`` goes beside ``action_id``: this action, on that agent. ``dependencies`` pins
    the root call's dependencies to agents.

    Raises:
        ErrorCallError: If the backend reports a task error.
        CriticalCallError: If the backend reports a critical task error.
        AgentLost: If the agent running the task died while it ran.
        DeniedError: If a person refused to let the task run (it was held for approval).
        ObjectGone: If a memory structure among the arguments no longer exists.
        StatePreconditionFailed: If the agent's state did not match ``state_requires``;
            nothing of the task ran.
        RootOnlyAssignError: If a ``parent``/``dependency``/``method`` call is routed
            to a postman that can only create root tasks.
    """
    # Only when set: a postman from before holds and policies takes neither.
    asked: dict[str, Any] = {}
    if ephemeral:
        asked["ephemeral"] = True
    if agent_id is not None:
        asked["agent"] = agent_id
    if prompt is not None:
        asked["prompt"] = prompt
    if policy is not None:
        asked["policy"] = policy
    if state_requires:
        asked["state_requires"] = state_requires
    if on_lost is not None:
        asked["on_lost"] = on_lost
    if max_resumes is not None:
        asked["max_resumes"] = max_resumes
    if inquire_after is not None:
        asked["inquire_after"] = inquire_after
    if balance is not None:
        asked["balance"] = balance
    if ticket is not None:
        asked["ticket"] = ticket
    if dependencies:
        asked["dependencies"] = dependencies
    async for i in postman.aassign(
        args=args or {},
        capture=capture,
        reference=reference or str(uuid.uuid4()),
        hooks=tuple(hooks or []),
        action=action_id,
        implementation=implementation_id,
        parent=parent,
        dependency=dependency,
        method=method,
        escalate_to_interrupt=escalate_to_interrupt,
        cancel_timeout=cancel_timeout,
        call_key=call_key,
        **asked,
    ):
        if i.kind == TaskEventKind.YIELD:
            yield i.returns

        if i.kind == TaskEventKind.COMPLETED:
            return

        if i.kind == TaskEventKind.FAILED:
            value = getattr(i, "value", None)
            raise failed_call(
                i.message,
                value.get("code") if isinstance(value, dict) else None,
                task=getattr(i, "task", None),
            )

        if i.kind == TaskEventKind.CRITICAL:
            raise CriticalCallError(i.message)

        # Not a failure: the agent running it died, and how it ended is unknown. Whoever
        # called decides, with what is known (``AgentLost.started`` and friends).
        if i.kind == TaskEventKind.LOST:
            raise AgentLost.from_details(getattr(i, "value", None), message=i.message)

        # Held for approval and refused: nothing ran. Its own error, so the caller can
        # tell "the person said no" from a failure.
        if i.kind == TaskEventKind.DENIED:
            raise DeniedError(i.message, task=getattr(i, "task", None))

        # CANCELLED and INTERRUPTED are terminal too. Somebody else (a user in the UI,
        # an interrupt cascading down a tree) can end a task this call is waiting on;
        # without these arms the stream simply never ended and the caller hung forever.
        # The agent-side postman surfaces them the same way (``agents.caller._adapt``).
        if i.kind in (TaskEventKind.CANCELLED, TaskEventKind.INTERRUPTED):
            raise CriticalCallError(
                i.message or f"The task was {i.kind.value.lower()} before it completed."
            )


async def acall_dependency_raw(
    dependency_key: ID,
    method: str,
    kwargs: dict[str, JSONSerializable],
    *,
    postman: Postman,
    reference: str | None = None,
    hooks: list[HookInput] | None = None,
    parent: Assign | None = None,
    capture: bool = False,
    ephemeral: bool = False,
    call_policy: "CallPolicy | None" = None,
    call_key: str | None = None,
    ticket: int | None = None,
) -> Any:  # noqa: ANN401 -- the raw backend payload
    """Call a method on a dependency with already serialized arguments.

    ``call_key`` names this one call within its parent, for a caller that keys its own calls
    (a flow engine): a resumed parent finds the call again by it.

    A dependency method call is never a root, so it can only be originated over the
    agent socket — which is the postman bound while an actor body runs. Calling it from
    outside a task raises ``RootOnlyAssignError``.

    ``cached`` and ``log`` are gone rather than accepted-and-ignored: the backend dropped
    both fields from ``AssignInput`` (``cached`` had already been documented there as
    having no effect — replay is decided caller-side via ``reusableTaskFor``), and a
    parameter that is deleted on the first line of the body only lies to its callers.
    """
    returns = tuple()

    async for r in _astream_raw(
        postman,
        args=kwargs,
        reference=reference,
        hooks=hooks,
        capture=capture,
        ephemeral=ephemeral,
        parent=_resolve_parent(parent),
        dependency=dependency_key,
        method=method,
        call_key=call_key,
        on_lost=call_policy.on_lost if call_policy else None,
        max_resumes=call_policy.max_resumes if call_policy else None,
        inquire_after=call_policy.inquire_after if call_policy else None,
        balance=call_policy.balance if call_policy else None,
        ticket=ticket,
    ):
        returns = r

    return returns


async def aiterate_dependency_raw(
    dependency_key: ID,
    method: str,
    kwargs: dict[str, JSONSerializable],
    *,
    postman: Postman,
    reference: str | None = None,
    parent: Assign | None = None,
    call_key: str | None = None,
) -> AsyncGenerator[Any, None]:
    """Stream a generator method of a dependency with already serialized arguments, each yield raw.

    The streaming counterpart of :func:`acall_dependency_raw` (see there for ``call_key``).
    """
    async for raw_returns in _astream_raw(
        postman,
        args=kwargs,
        reference=reference,
        parent=_resolve_parent(parent),
        dependency=dependency_key,
        method=method,
        call_key=call_key,
    ):
        yield raw_returns


async def acall_dependency(
    definition: DefinitionInput,
    dependency_key: ID,
    method: str,
    *args: Any,
    postman: Postman,
    structure_registry: StructureRegistry,
    reference: str | None = None,
    hooks: list[HookInput] | None = None,
    parent: Assign | None = None,
    capture: bool = False,
    ephemeral: bool = False,
    call_policy: "CallPolicy | None" = None,
    **kwargs: Any,
) -> Any:  # noqa: ANN401 -- whatever the method returns, expanded
    """Call a method on a dependency and return expanded Python values."""

    ticket = reserve_call(postman, parent)
    try:
        shrinked_args = await ashrink_actor_args(
            definition, args, kwargs, structure_registry=structure_registry
        )
        raw_returns = await acall_dependency_raw(
            kwargs=shrinked_args,
            dependency_key=dependency_key,
            method=method,
            reference=reference,
            hooks=hooks,
            parent=parent,
            capture=capture,
            ephemeral=ephemeral,
            postman=postman,
            call_policy=call_policy,
            ticket=ticket,
        )
    finally:
        release_call(postman, parent, ticket)

    returns = await aexpand_actor_returns(definition, raw_returns, structure_registry)
    if len(returns) == 1:
        return returns[0]
    return returns


def call_dependency(*args: Any, **kwargs: Any) -> Any:  # noqa: ANN401
    """Synchronously call a method on a dependency.

    Blocking counterpart to :func:`acall_dependency` (see there for
    parameters).
    """
    return unkoil(acall_dependency, *args, **kwargs)


async def aiterate_dependency(
    definition: DefinitionInput,
    dependency_key: ID,
    method: str,
    *args: Any,
    postman: Postman,
    structure_registry: StructureRegistry,
    reference: str | None = None,
    hooks: list[HookInput] | None = None,
    parent: Assign | None = None,
    capture: bool = False,
    ephemeral: bool = False,
    call_policy: "CallPolicy | None" = None,
    **kwargs: Any,
) -> AsyncGenerator[Any, None]:
    """Stream a generator method of a dependency, each yield expanded."""
    ticket = reserve_call(postman, parent)
    try:
        shrinked_args = await ashrink_actor_args(
            definition, args, kwargs, structure_registry=structure_registry
        )
        async for raw_returns in _astream_raw(
            postman,
            args=shrinked_args,
            reference=reference,
            hooks=hooks,
            capture=capture,
            ephemeral=ephemeral,
            parent=_resolve_parent(parent),
            dependency=dependency_key,
            method=method,
            on_lost=call_policy.on_lost if call_policy else None,
            max_resumes=call_policy.max_resumes if call_policy else None,
            inquire_after=call_policy.inquire_after if call_policy else None,
            balance=call_policy.balance if call_policy else None,
            ticket=ticket,
        ):
            returns = await aexpand_actor_returns(
                definition, raw_returns, structure_registry
            )
            yield returns[0] if len(returns) == 1 else returns
    finally:
        release_call(postman, parent, ticket)


def iterate_dependency(*args: Any, **kwargs: Any) -> Any:  # noqa: ANN401
    """Blocking counterpart to :func:`aiterate_dependency` (see there for parameters)."""
    return unkoil_gen(aiterate_dependency, *args, **kwargs)
