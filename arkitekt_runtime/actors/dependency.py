"""A task's view of a declared dependency.

    def capture(camera: Camera, task: Task) -> bytes:
        return camera.snap(exposure_ms=10.0)   # a child of this task

``camera`` is an :class:`AgentDependencyProxy` the actor made for the task the
action runs in, handed the ``Task`` and the agent the way an injected client is
(the task it runs for is ambient, see :mod:`rath.task`). Each attribute is
one of the protocol's declared actions, an :class:`AgentMethodProxy`, and calling
it sends the call over the agent's socket as a child of that task, (de)serialized
with the actor's structure registry.

A dependency's state demands are not readable through the proxy.
"""

from collections.abc import AsyncIterator
from typing import Any

from arkitekt_spec.actions import ActionKind
from arkitekt_spec.declare.agents.errors import NoCallerError
from arkitekt_spec.declare.declare import DeclaredAgentAction, DeclaredAgentProtocol
from arkitekt_spec.declare.routes import THING_IDENTIFIER, Trajectory
from arkitekt_spec.declare.structures.registry import StructureRegistry
from arkitekt_spec.declare.task import LocalTask, StateRef
from arkitekt_spec.scalars import coerce_id

from arkitekt_runtime import messages
from arkitekt_runtime.actors.types import ActorContext
from arkitekt_runtime.calls import (
    acall_dependency,
    aiterate_dependency,
    call_dependency,
    iterate_dependency,
)
from arkitekt_runtime.locks import RequestedLocks
from arkitekt_runtime.ref import Ref
from arkitekt_runtime.task import Task


def _by_name(value: object) -> object:
    """What ``arm.carry(holder, to_stage)`` sends: a dependency and an unused route are named
    as the workflow names them, which the server binds."""
    if isinstance(value, AgentDependencyProxy):
        return Ref(identifier=THING_IDENTIFIER, id=value._key)
    if isinstance(value, Trajectory) and not value and value.route is not None:
        route = value.route
        return {"mover": route.mover, "source": route.source, "target": route.target}
    return value


def _check_things(values: list[object]) -> None:
    """``racks.of(holder)`` finds where the holder is: only the holder goes along it."""
    moved = {v._key for v in values if isinstance(v, AgentDependencyProxy)}
    for value in values:
        thing = value.thing if isinstance(value, Trajectory) else None
        if isinstance(thing, AgentDependencyProxy) and thing._key not in moved:
            raise TypeError(
                f"The route is `of({thing._key})`: hand over {thing._key} with it"
            )


class AgentMethodProxy:
    """One method of a dependency, called on behalf of one task.

    Made by :class:`AgentDependencyProxy` for the task the action runs in, never by
    user code. The call is parented to the task's assignment, goes out over the
    agent's socket (``agent.caller_postman``, read when the call is made) and is
    (de)serialized with the actor's structure registry: the one the protocol's ports
    were built against. Nothing is looked up from context.
    """

    def __init__(
        self,
        dependency_key: str,
        method: str,
        action: DeclaredAgentAction[Any, Any],
        *,
        task: Task,
        agent: ActorContext,
        structure_registry: StructureRegistry,
    ) -> None:
        self.dependency_key = dependency_key
        self.method = method
        self.action = action
        self.is_async = action.is_async
        self.is_generator = action.definition.kind == ActionKind.GENERATOR
        self.task = task
        self.agent = agent
        self.structure_registry = structure_registry

    def _call_args(
        self, args: tuple[Any, ...], kwargs: dict[str, Any]
    ) -> tuple[Any, ...]:
        _check_things([*args, *kwargs.values()])
        return (
            self.action.definition,
            coerce_id(self.dependency_key),
            self.method,
            *map(_by_name, args),
        )

    def _call_kwargs(self, kwargs: dict[str, Any]) -> dict[str, Any]:
        kwargs = {key: _by_name(value) for key, value in kwargs.items()}
        kwargs.setdefault("parent", self.task.assignment)
        kwargs.setdefault("postman", self.agent.caller_postman)
        kwargs.setdefault("structure_registry", self.structure_registry)
        # How the app said its calls of this method are to be treated (``@policy``).
        kwargs.setdefault("call_policy", self.action.policy)
        return kwargs

    def call(self, *args: Any, **kwargs: Any) -> object:
        """Call the dependency's method and block for its result."""
        return call_dependency(
            *self._call_args(args, kwargs), **self._call_kwargs(kwargs)
        )

    async def acall(self, *args: Any, **kwargs: Any) -> object:
        """Call the dependency's method and await its result."""
        return await acall_dependency(
            *self._call_args(args, kwargs), **self._call_kwargs(kwargs)
        )

    def iterate(self, *args: Any, **kwargs: Any) -> object:
        """Stream the dependency's generator method, blocking between its yields."""
        return iterate_dependency(
            *self._call_args(args, kwargs), **self._call_kwargs(kwargs)
        )

    def aiterate(self, *args: Any, **kwargs: Any) -> AsyncIterator[object]:
        """Stream the dependency's generator method as an async iterator."""
        return aiterate_dependency(
            *self._call_args(args, kwargs), **self._call_kwargs(kwargs)
        )

    def __call__(self, *args: Any, **kwargs: Any) -> Any:  # noqa: ANN401 -- stands in for the declared method: a stream, an awaitable or a value, as the protocol says
        """Call as the protocol declared the method.

        A method annotated as a generator streams (an iterator, async if the method is
        ``async``); any other returns its result (awaitable if ``async``).
        """
        if self.is_generator:
            if self.is_async:
                return self.aiterate(*args, **kwargs)
            return self.iterate(*args, **kwargs)
        if self.is_async:
            return self.acall(*args, **kwargs)

        return self.call(*args, **kwargs)


class AgentDependencyProxy:
    """A declared dependency, as the action that asked for it sees it.

    Made by the actor for one task, never by user code: ``def capture(camera: Camera)``
    receives one of these, and ``camera.snap(...)`` calls the resolved agent's action
    as a child of that task. Its attributes are the protocol's actions and nothing
    else; everything of its own is underscore-prefixed, since a declared protocol
    never has such members (see :class:`~rekuest.declare.DeclaredAgentProtocol`),
    so no attribute here can shadow a declared method.
    """

    def __init__(
        self,
        key: str,
        protocol: DeclaredAgentProtocol[Any],
        *,
        task: Task | LocalTask,
        agent: ActorContext,
        structure_registry: StructureRegistry,
    ) -> None:
        """Bind the dependency under ``key`` to ``task`` and ``agent``.

        Args:
            key: The dependency's key on the implementation (the parameter name).
            protocol: The protocol the app declared for the parameter's annotation.
            task: The task the action runs for; its calls become children of it.
            agent: The agent running the actor; calls leave over its socket.
            structure_registry: The actor's registry, which built the protocol's ports.

        Raises:
            NoCallerError: If ``task`` runs for no assignment (a ``Task.local()``): a
                dependency call is never a root, so there is nothing to parent it to.
        """
        if not isinstance(task, Task) or task.assignment is None:
            raise NoCallerError(
                f"Dependency '{key}' can only be called for an assignment; task "
                f"{task.id!r} runs for none (Task.local()?)."
            )
        self._key = key
        self._protocol = protocol
        self._task = task
        self._agent = agent
        self._structure_registry = structure_registry

    def __getattr__(self, name: str) -> "AgentMethodProxy | RequestedLocks | StateRef":
        """The method proxy for the declared action ``name``, the declared lock ``name`` (to
        have for a ``with`` block), or a :class:`StateRef` for the declared state ``name``
        (what ``task.guard`` watches; its value is not read here).

        Raises:
            AttributeError: If the protocol declares no such action, lock or state.
        """
        action = self._protocol.actions.get(name)
        if action is None:
            # Every thing has that one (`Thing.moving`).
            moving = self._protocol.thing is not None and name == "moving"
            if moving or name in self._protocol.locks:
                return RequestedLocks(
                    self._agent,
                    self._task.id,
                    (messages.LockRef(dependency=self._key, key=name),),
                )
            if name in self._protocol.states:
                return StateRef(dependency=self._key, state=name)
            raise AttributeError(
                f"'{self._protocol.interface}' (dependency '{self._key}') has no "
                f"action '{name}'. Its actions are: "
                f"{', '.join(sorted(self._protocol.actions)) or 'none'}."
            )
        return AgentMethodProxy(
            self._key,
            name,
            action,
            task=self._task,
            agent=self._agent,
            structure_registry=self._structure_registry,
        )

    def __dir__(self) -> list[str]:
        return sorted(self._protocol.actions)


__all__ = ["AgentDependencyProxy", "AgentMethodProxy"]
