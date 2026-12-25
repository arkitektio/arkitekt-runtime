"""Calling a fetched ``Action`` or ``Implementation``.

The half of the call surface that holds a fetched model and reads ``.id`` off it;
:mod:`rekuest.calls` is the half that only ever sees ids. The split is load-bearing:
``rekuest.calls`` is importable without pulling in the generated client surface, and the
agnostic runtime (:mod:`rekuest.actors.dependency`, :mod:`rekuest.agents.hooks.startup`)
relies on that. This module names neither: ``tests/test_layering.py`` reserves ``rekuest.api.schema``
for ``rekuest/client/``, so the target is described structurally and the raw entry points
take plain ids.

**Neither half knows a client.** A :class:`~rekuest.client.client.Rekuest` calls in here
with its own postman and run, a :class:`~arkitekt_runtime.task.Task` with its agent's.

The target is found at run time, so nothing static says what it takes or returns: it is
called **by reference** (:mod:`arkitekt_runtime.ref`). ``origin`` is the run its
references expand through. Every entry point is private: what is public is the two classes.
"""

from collections.abc import AsyncGenerator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol, cast, runtime_checkable

from arkitekt_spec.declare.structures.types import JSONSerializable
from arkitekt_spec.declare.targets import CallTarget, ImplementationTarget
from arkitekt_spec.declare.task import AssignPrompt, HookInput, StateRequirement
from arkitekt_spec.scalars import ID, coerce_id

from arkitekt_runtime.calls import (
    _astream_raw,
    _resolve_parent,
    release_call,
    reserve_call,
)
from arkitekt_runtime.messages import Assign
from arkitekt_runtime.postmans.types import Postman
from arkitekt_runtime.structures.serialization.postman import (
    aexpand_returns,
    ashrink_args,
)
from arkitekt_runtime.types import (
    ActionNameInput,
    ArgNameInput,
    LockNameInput,
    MappedAgentInput,
    ResolvedDependencyInput,
    SlotNameInput,
    StateNameInput,
    TaskPolicy,
)

__all__ = ["AgentTarget", "Bind", "Bindings"]


@runtime_checkable
class _Identified(Protocol):
    """The least a target must have: a name the socket knows it by."""

    @property
    def id(self) -> Any:  # noqa: ANN401 -- an ID scalar
        """What the socket calls this."""
        ...


#: The agent a call is to run on: its id, or anything fetched that carries one.
AgentTarget = str | _Identified


@dataclass(frozen=True)
class Bind:
    """An agent to pin, with what the implementation names otherwise.

    ``Bind(bench, slots={"left": "tray_a"}, actions={"carry": "transport"})``: the
    implementation's ``bench.left`` is the bench's ``tray_a``, its ``bench.carry`` the
    bench's ``transport``. A family maps to a family (``{"rack": "positions"}``).
    ``args`` is per method: ``args={"carry": {"plate": "labware"}}``. The value goes over as
    it is, so the two must mean the same thing in the same unit.
    """

    agent: AgentTarget
    slots: Mapping[str, str] = field(default_factory=dict)
    actions: Mapping[str, str] = field(default_factory=dict)
    states: Mapping[str, str] = field(default_factory=dict)
    locks: Mapping[str, str] = field(default_factory=dict)
    args: Mapping[str, Mapping[str, str]] = field(default_factory=dict)


#: The agents a call pins its dependencies to, by key: one, or several for a family.
Bindings = Mapping[str, AgentTarget | Bind | Sequence[AgentTarget | Bind]]


def _resolve_target(
    target: "CallTarget | ImplementationTarget",
) -> tuple[CallTarget, Any]:
    """Resolve a target into ``(action, implementation_id)``.

    Gated on ``id`` rather than on the full :class:`CallTarget`: a partly built model --
    ``Action.model_construct(id=...)``, which the tests use -- carries no ports, and
    refusing it here would report "not an action" about something that is one. Missing
    ports are the serializer's complaint to make, against the real port list.
    """
    if isinstance(target, ImplementationTarget):
        return target.action, target.id
    if isinstance(target, _Identified):
        return cast("CallTarget", target), None
    raise ValueError(
        "A call target is an Action or an Implementation (something the socket can name "
        f"by id); got {type(target).__name__}"
    )


def _action_id(action: CallTarget, implementation_id: Any) -> Any:  # noqa: ANN401 -- an ID scalar
    """The action to name on the wire: none when an implementation is named.

    The server takes an action before an implementation and runs whichever agent of it is
    free, so naming both would drop the implementation the caller chose (an agent's own
    window, say, rather than any other agent of the same app).
    """
    return None if implementation_id is not None else action.id


def _agent_id(agent: "AgentTarget | None", implementation_id: Any) -> ID | None:  # noqa: ANN401 -- an ID scalar
    """The agent to name on the wire beside the action: its id, however it was given.

    Raises:
        ValueError: If an implementation is named as well: it already names its agent.
    """
    if agent is None:
        return None
    if implementation_id is not None:
        raise ValueError(
            "An implementation already names its agent, so on_agent= cannot be given with "
            "it: call the implementation alone, or its action with on_agent=."
        )
    return coerce_id(agent)


def _targets(
    agents: "AgentTarget | Bind | Sequence[AgentTarget | Bind]",
) -> "Sequence[AgentTarget | Bind]":
    """The agents a binding names: one, or several (a string is one, not its letters)."""
    if isinstance(agents, (list, tuple)):
        return agents
    return (cast("AgentTarget | Bind", agents),)


def _bound(bind: "Bindings | None") -> tuple[ResolvedDependencyInput, ...] | None:
    """What ``bind`` says on the wire: each dependency key with the agents it is pinned to."""
    if not bind:
        return None
    return tuple(
        ResolvedDependencyInput(
            key=key,
            auto_resolve=False,
            mapped_agents=tuple(_mapped(key, agent) for agent in _targets(agents)),
        )
        for key, agents in bind.items()
    )


def _mapped(key: str, agent: "AgentTarget | Bind") -> MappedAgentInput:
    if not isinstance(agent, Bind):
        return MappedAgentInput(key=key, agent=coerce_id(agent))
    return MappedAgentInput(
        key=key,
        agent=coerce_id(agent.agent),
        slots=tuple(SlotNameInput(name=n, slot=s) for n, s in agent.slots.items())
        or None,
        actions=tuple(
            ActionNameInput(name=n, action=a) for n, a in agent.actions.items()
        )
        or None,
        states=tuple(StateNameInput(name=n, state=s) for n, s in agent.states.items())
        or None,
        locks=tuple(LockNameInput(name=n, lock=k) for n, k in agent.locks.items())
        or None,
        args=tuple(
            ArgNameInput(method=method, name=n, arg=a)
            for method, args in agent.args.items()
            for n, a in args.items()
        )
        or None,
    )


async def _aiterate_raw(
    *,
    postman: Postman,
    kwargs: dict[str, JSONSerializable] | None = None,
    action_id: Any = None,  # noqa: ANN401 -- an ID scalar
    implementation_id: Any = None,  # noqa: ANN401 -- an ID scalar
    parent: Assign | None = None,
    reference: str | None = None,
    hooks: list[HookInput] | None = None,
    capture: bool = False,
    ephemeral: bool = False,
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
    on_agent: "AgentTarget | None" = None,
    bind: "Bindings | None" = None,
    ticket: int | None = None,
) -> AsyncGenerator[Any, None]:
    """Stream the raw YIELD payloads of a remote call.

    Operates on already-serialized arguments and yields transport-level payloads;
    prefer :func:`_aiterate` unless you are deliberately working at that level.

    Raises:
        ValueError: If ``on_agent`` is given with an implementation.
    """
    async for returns in _astream_raw(
        postman,
        args=kwargs,
        reference=reference,
        hooks=hooks,
        capture=capture,
        ephemeral=ephemeral,
        action_id=action_id,
        implementation_id=implementation_id,
        agent_id=_agent_id(on_agent, implementation_id),
        dependencies=_bound(bind),
        parent=_resolve_parent(parent),
        escalate_to_interrupt=escalate_to_interrupt,
        cancel_timeout=cancel_timeout,
        call_key=call_key,
        prompt=prompt,
        policy=policy,
        state_requires=state_requires,
        on_lost=on_lost,
        max_resumes=max_resumes,
        inquire_after=inquire_after,
        balance=balance,
        ticket=ticket,
    ):
        yield returns


async def _acall_raw(
    *,
    postman: Postman,
    kwargs: dict[str, JSONSerializable] | None = None,
    action_id: Any = None,  # noqa: ANN401 -- an ID scalar
    implementation_id: Any = None,  # noqa: ANN401 -- an ID scalar
    parent: Assign | None = None,
    reference: str | None = None,
    hooks: list[HookInput] | None = None,
    capture: bool = False,
    ephemeral: bool = False,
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
    on_agent: "AgentTarget | None" = None,
    bind: "Bindings | None" = None,
    ticket: int | None = None,
) -> Any:  # noqa: ANN401 -- the raw backend payload, whatever the action returned
    """Run a call with already-serialized arguments and return the final YIELD payload.

    Raises:
        ValueError: If ``on_agent`` is given with an implementation.
        ErrorCallError: If the backend reports a recoverable task error.
        CriticalCallError: If the backend reports a critical task error.
    """
    returns = tuple()
    async for r in _aiterate_raw(
        postman=postman,
        kwargs=kwargs,
        action_id=action_id,
        implementation_id=implementation_id,
        parent=parent,
        reference=reference,
        hooks=hooks,
        capture=capture,
        ephemeral=ephemeral,
        escalate_to_interrupt=escalate_to_interrupt,
        cancel_timeout=cancel_timeout,
        call_key=call_key,
        prompt=prompt,
        policy=policy,
        state_requires=state_requires,
        on_lost=on_lost,
        max_resumes=max_resumes,
        inquire_after=inquire_after,
        balance=balance,
        on_agent=on_agent,
        bind=bind,
        ticket=ticket,
    ):
        returns = r
    return returns


async def _acall(
    target: "CallTarget | ImplementationTarget",
    *args: Any,
    postman: Postman,
    origin: Any = None,  # noqa: ANN401 -- the BoundApp references expand through
    parent: Assign | None = None,
    reference: str | None = None,
    hooks: list[HookInput] | None = None,
    capture: bool = False,
    ephemeral: bool = False,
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
    on_agent: "AgentTarget | None" = None,
    bind: "Bindings | None" = None,
    **kwargs: Any,
) -> Any:  # noqa: ANN401 -- whatever the action returns, expanded
    """Call an action and return its result, structures as :class:`~arkitekt_runtime.ref.Ref`.

    ``on_agent`` is the agent the action is to run on (its id, or something fetched that
    carries one) rather than whichever agent of it is free: what a stateful action needs.
    ``bind`` pins dependencies to agents (or things), by dependency key.

    Raises:
        ValueError: If the target is neither an action nor an implementation, or is an
            implementation and ``on_agent`` is given as well.
        ErrorCallError: If the backend reports a task error.
        CriticalCallError: If the backend reports a critical task error.
    """
    action, implementation_id = _resolve_target(target)
    agent_id = _agent_id(
        on_agent, implementation_id
    )  # refused before anything is shrunk

    ticket = reserve_call(postman, parent)
    try:
        # An action found at run time says nothing static about its types: it is
        # called by reference (arkitekt_runtime.ref).
        shrinked_args = await ashrink_args(
            action, args, kwargs, structure_registry=None
        )
        raw_returns = await _acall_raw(
            postman=postman,
            kwargs=shrinked_args,
            action_id=_action_id(action, implementation_id),
            implementation_id=implementation_id,
            parent=parent,
            reference=reference,
            hooks=hooks,
            capture=capture,
            ephemeral=ephemeral,
            escalate_to_interrupt=escalate_to_interrupt,
            cancel_timeout=cancel_timeout,
            call_key=call_key,
            prompt=prompt,
            policy=policy,
            state_requires=state_requires,
            on_lost=on_lost,
            max_resumes=max_resumes,
            inquire_after=inquire_after,
            balance=balance,
            on_agent=agent_id,
            bind=bind,
            ticket=ticket,
        )
    finally:
        release_call(postman, parent, ticket)
    returns = await aexpand_returns(
        action, raw_returns, structure_registry=None, origin=origin
    )
    if len(returns) == 1:
        return returns[0]
    return returns


async def _aiterate(
    target: "CallTarget | ImplementationTarget",
    *args: Any,
    postman: Postman,
    origin: Any = None,  # noqa: ANN401 -- the BoundApp references expand through
    parent: Assign | None = None,
    reference: str | None = None,
    hooks: list[HookInput] | None = None,
    capture: bool = False,
    ephemeral: bool = False,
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
    on_agent: "AgentTarget | None" = None,
    bind: "Bindings | None" = None,
    **kwargs: Any,
) -> AsyncGenerator[Any, None]:
    """Stream a generator action's yields, by reference (``on_agent`` as in :func:`_acall`)."""
    action, implementation_id = _resolve_target(target)
    agent_id = _agent_id(
        on_agent, implementation_id
    )  # refused before anything is shrunk

    ticket = reserve_call(postman, parent)
    try:
        # An action found at run time says nothing static about its types: it is
        # called by reference (arkitekt_runtime.ref).
        shrinked_args = await ashrink_args(
            action, args, kwargs, structure_registry=None
        )
        async for raw_returns in _aiterate_raw(
            postman=postman,
            kwargs=shrinked_args,
            action_id=_action_id(action, implementation_id),
            implementation_id=implementation_id,
            parent=parent,
            reference=reference,
            hooks=hooks,
            capture=capture,
            ephemeral=ephemeral,
            escalate_to_interrupt=escalate_to_interrupt,
            cancel_timeout=cancel_timeout,
            call_key=call_key,
            prompt=prompt,
            policy=policy,
            state_requires=state_requires,
            on_lost=on_lost,
            max_resumes=max_resumes,
            inquire_after=inquire_after,
            balance=balance,
            on_agent=agent_id,
            bind=bind,
            ticket=ticket,
        ):
            returns = await aexpand_returns(
                action, raw_returns, structure_registry=None, origin=origin
            )
            if len(returns) == 1:
                yield returns[0]
            else:
                yield returns
    finally:
        release_call(postman, parent, ticket)
