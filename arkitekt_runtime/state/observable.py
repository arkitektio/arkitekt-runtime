import contextlib
import dataclasses
import functools
import threading
from collections.abc import Callable, Iterable, Iterator
from typing import (
    TYPE_CHECKING,
    Any,
    Generic,
    SupportsIndex,
    TypeVar,
    cast,
    overload,
)

if TYPE_CHECKING:
    from _typeshed import SupportsKeysAndGetItem, SupportsRichComparison

from arkitekt_spec.actions import (
    PortKind,
    ReturnPortInput,
    StateDefinitionInput,
)
from arkitekt_spec.declare.state.publish import Patch, StateHolder
from arkitekt_spec.declare.structures.types import StateDeclaration

from arkitekt_runtime.state.gate import TaskClosedError, TaskGate
from arkitekt_runtime.state.tolerance import tolerances_of

# --- JSON Pointer Utilities (RFC 6901) ---


def _escape_json_pointer(key: str) -> str:
    """Escape special characters for JSON Pointer (RFC 6901).

    Per RFC 6901:
    - '~' is escaped as '~0'
    - '/' is escaped as '~1'
    """
    return key.replace("~", "~0").replace("/", "~1")


def _make_path(base: str, key: str | int) -> str:
    """Create a JSON Pointer path by appending a key to a base path."""
    escaped_key = _escape_json_pointer(str(key)) if isinstance(key, str) else str(key)
    return f"{base}/{escaped_key}"


# --- Configuration ---


@dataclasses.dataclass
class Marks:
    """What is said of a task's changes while it runs, and changes as it goes on."""

    lifecycle: str | None = None
    """Set by the runtime while the task is not in its ordinary course (``CLEANUP`` once
    it is being stopped)."""
    qualifiers: tuple[str, ...] = ()
    """What the app says its changes are for right now (``task.qualified``)."""


@dataclasses.dataclass(frozen=True)
class Mutation:
    """Who is changing a state: the task, for the patches' correlation.

    With a ``gate`` (the task's), a change is refused -- before anything is
    changed -- once the task's end has been reported.

    Locks play no part here. A state's ``required_locks`` are the locks an action
    taking it holds (inferred when the action is declared), so two tasks never
    command the same thing at once; who may *write* the state is not restricted.
    A change made outside a task (a manager's, a background hook's) is simply
    not correlated with one.
    """

    correlation_id: str | None = None
    gate: TaskGate | None = dataclasses.field(default=None, compare=False)
    marks: Marks | None = dataclasses.field(default=None, compare=False)
    """The task's marks, which its patches carry as they are when each is made."""


OUTSIDE_TASK = Mutation()
"""What a change made on the state object itself (not through a task's view) counts as."""


@dataclasses.dataclass
class StateConfig:
    """Configuration for evented objects, storing the state interface name and schema.

    One per state *instance*, shared by all of its evented children, so it is also
    where that instance's publisher and the mutation in progress live.
    """

    state_name: str
    definition: StateDefinitionInput
    publisher: StateHolder | None = dataclasses.field(default=None, compare=False)
    """Where patches go: the agent that adopted the state. None until then."""
    active: Mutation | None = dataclasses.field(default=None, init=False, compare=False)
    """The mutation a task's write view is making right now, for one operation."""
    pending: "list[Patch] | None" = dataclasses.field(
        default=None, init=False, compare=False
    )
    """The update being put together (see :meth:`updating`); None while there is none."""
    lock: threading.RLock = dataclasses.field(
        default_factory=threading.RLock, init=False, compare=False, repr=False
    )
    """Serializes changes: tasks in worker threads write the same instance."""
    withheld: "dict[tuple[int, str], tuple[Any, Mutation]]" = dataclasses.field(
        default_factory=dict, init=False, compare=False, repr=False
    )
    """What tasks changed too little to report (see ``Tolerance``): the part, by it and
    the field's name, and the change that left it so."""
    is_loose: bool = dataclasses.field(default=False, init=False, compare=False)
    """Whether this is the config of what a state no longer holds (see :meth:`loose`)."""
    _loose: "StateConfig | None" = dataclasses.field(
        default=None, init=False, compare=False, repr=False
    )

    @property
    def loose(self) -> "StateConfig":
        """The config of what this state held and no longer does: it reports nothing."""
        if self.is_loose:
            return self
        if self._loose is None:
            self._loose = StateConfig(self.state_name, self.definition)
            self._loose.is_loose = True
        return self._loose

    @classmethod
    def for_declaration(cls, declaration: StateDeclaration) -> "StateConfig":
        """A fresh config for one instance of a declared state."""
        return cls(
            state_name=declaration.interface,
            definition=declaration.definition,
        )

    @property
    def mutation(self) -> Mutation:
        return self.active or OUTSIDE_TASK

    @contextlib.contextmanager
    def mutating(self, mutation: Mutation) -> Iterator[None]:
        """Make one synchronous operation count as ``mutation`` (a task's view calls this).

        The task's gate is entered for the whole operation, and before it changes
        anything: a task that has ended changes nothing, and one whose end is being
        reported is waited for.
        """
        with self.lock:
            gate = mutation.gate
            if gate is not None and not gate.enter():
                raise TaskClosedError(
                    f"Cannot modify state '{self.state_name}': task "
                    f"{mutation.correlation_id} has already ended"
                )
            previous = self.active
            self.active = mutation
            try:
                # One operation is one update, whatever it takes apart into.
                with self.updating():
                    yield
            finally:
                self.active = previous
                if gate is not None:
                    gate.leave()

    @contextlib.contextmanager
    def updating(self) -> Iterator[None]:
        """Make every change in the block one update of the state.

        An update is the unit a state changes by: it takes the state from one revision to
        the next, and whoever follows the state sees all of it or none of it. One operation
        on a state (``moves.update({...})``, ``items.extend([...])``) is one update however
        many JSON Patch operations describe it, and so is everything a task does inside
        ``task.updating(state)``.

        The state's lock is held for the block, so no other thread's change lands in the
        middle of it. The update is handed on when the outermost block is left, also when
        it is left by an exception: what was changed until then was changed.
        """
        with self.lock:
            if self.pending is not None:
                yield  # inside an update already: its changes join it
                return
            self.pending = []
            try:
                yield
            finally:
                patches, self.pending = self.pending, None
                self._hand_on(patches)

    def _hand_on(self, patches: "list[Patch]") -> None:
        if patches and self.publisher is not None:
            self.publisher.publish_update(self.state_name, patches)

    def publish(self, patch: Patch) -> None:
        """Add ``patch`` to the update being put together, or hand it on as one of its own.

        An update is one task's, said one way: a change that is another task's, or marked
        otherwise, than what the update holds so far (two coroutines of one thread inside
        the same block) closes that update and starts the next.
        """
        with self.lock:
            if self.pending is None:
                self._hand_on([patch])
                return
            if self.pending and _said_of(self.pending[0]) != _said_of(patch):
                patches, self.pending = self.pending, []
                self._hand_on(patches)
            self.pending.append(patch)


def _said_of(patch: Patch) -> tuple[str | None, str | None, tuple[str, ...]]:
    """What an update says of every change in it: who made it, and what is said of it."""
    return (patch.correlation_id, patch.lifecycle, tuple(patch.qualifiers))


def config_of(obj: Any) -> StateConfig | None:  # noqa: ANN401
    """The config of an evented state object or container, if it is one."""
    return getattr(obj, "_event_config", None) or getattr(obj, "_config", None)


class ContainerView:
    """What a state's view hands out in place of a list or a dict it holds.

    A view is how a container is *reached*, never what a state holds: wherever one is
    stored or sent, it is the container it shows that is (see :func:`unwrapped`).
    """

    __slots__ = ("_target",)

    def __reduce_ex__(self, protocol: SupportsIndex) -> Any:  # noqa: ANN401
        """Copied or pickled, it is the plain container it shows."""
        return _detached(self).__reduce_ex__(protocol)


def unwrapped(value: Any) -> Any:  # noqa: ANN401
    """The container a view shows, or ``value`` itself when it is no view."""
    while isinstance(value, ContainerView):
        value = object.__getattribute__(value, "_target")
    return value


def _tracked(obj: object) -> bool:
    """Whether ``obj`` is a dataclass instance of a state (or a view of one)."""
    return getattr(type(obj), "_is_evented_wrapper", False) is True


def _shown(obj: object) -> bool:
    """Whether ``obj`` is a view: what shows a part of a state, not the part itself."""
    if isinstance(obj, ContainerView):
        return True
    return _tracked(obj) and "_is_evented_wrapper" not in vars(type(obj))


def _declared_class(obj: object) -> type:
    """The class the app wrote, below what makes an instance evented or a view."""
    for cls in type(obj).__mro__:
        if "_is_evented_wrapper" in vars(cls):
            return cls.__bases__[0]
    return type(obj)


#: What an evented instance or a view keeps in the instance dict for itself.
_BOOKKEEPING = frozenset(
    {
        "_event_config",
        "_event_path",
        "_event_port",
        "_event_within",
        "_event_reported",
        "__rekuest_mutations__",
    }
)


def _detached(value: Any, *, reporting: bool = False) -> Any:  # noqa: ANN401
    """``value`` as it is now, plain: a later change of the state does not reach it.

    ``reporting`` it, whatever was withheld inside it is said with it.
    """
    value = unwrapped(value)
    if isinstance(value, dict):
        return {
            key: _detached(item, reporting=reporting) for key, item in dict.items(value)
        }
    if isinstance(value, list):
        return [_detached(item, reporting=reporting) for item in list.__iter__(value)]
    if _tracked(value):
        if reporting:
            vars(value).pop("_event_reported", None)
        copy = object.__new__(_declared_class(value))
        for name, item in list(vars(value).items()):
            if name not in _BOOKKEEPING:
                object.__setattr__(copy, name, _detached(item, reporting=reporting))
        return copy
    return value


def _same(old: Any, new: Any) -> bool:  # noqa: ANN401
    """Whether ``new``, written where ``old`` is, changes nothing. In doubt it does.

    Stricter than ``==`` (``True`` is not ``1``), and NaN is NaN. A value that cannot be
    hashed (an array, a mutable model) may have been changed in place since it was
    reported, so it never counts as the same. The state's own lists, dicts and dataclasses
    may be compared: they report each change.
    """
    new = unwrapped(new)
    if isinstance(old, EventedDict):
        return (
            isinstance(new, dict)
            and len(old) == len(new)
            and all(
                key in new and _same(item, dict.__getitem__(new, key))
                for key, item in dict.items(old)
            )
        )
    if isinstance(old, EventedList):
        return (
            isinstance(new, list)
            and len(old) == len(new)
            and all(
                _same(a, b)
                for a, b in zip(list.__iter__(old), list.__iter__(new), strict=True)
            )
        )
    if _tracked(old):
        if vars(old).get("_event_reported"):
            return False  # it is not what was reported
        return _declared_class(old) is _declared_class(new) and all(
            _same(
                object.__getattribute__(old, field.name),
                object.__getattribute__(new, field.name),
            )
            for field in dataclasses.fields(old)
        )
    if type(old) is not type(new):
        return False
    if isinstance(old, tuple):
        return len(old) == len(new) and all(
            _same(a, b) for a, b in zip(old, new, strict=True)
        )
    try:
        hash(old)
        return bool(old == new) or bool(old != old and new != new)
    except Exception:  # noqa: BLE001 - a comparison that fails settles nothing
        return False


def _is_itself(old: Any, new: Any) -> bool:  # noqa: ANN401
    """Whether ``new`` is the very part of the state that is there (``state.a += [1]``)."""
    new = unwrapped(new)
    if isinstance(old, (EventedDict, EventedList)):
        return new is old
    return _tracked(old) and _tracked(new) and vars(new) is vars(old)


def _taken_in(value: Any) -> bool:  # noqa: ANN401
    """Whether storing ``value`` makes an instance of the app's a part of the state.

    A dict or a list is copied in, a dataclass instance is not: the app goes on changing
    the state through it, so it is stored also when it equals what was there. So does
    what the state held before.
    """
    value = unwrapped(value)
    if _is_loose(value):
        return True
    if isinstance(value, dict):
        return any(_taken_in(item) for item in dict.values(value))
    if isinstance(value, list):
        return any(_taken_in(item) for item in list.__iter__(value))
    return dataclasses.is_dataclass(value)


def _written(old: Any, new: Any) -> tuple[bool, bool]:  # noqa: ANN401
    """What writing ``new`` where ``old`` is takes: whether to store it, and to report it."""
    if _is_itself(old, new):
        return False, False
    if _same(old, new):
        return _taken_in(new), False
    return True, True


def _move(value: Any, path: str) -> None:  # noqa: ANN401
    """A part of a state is at ``path`` now, and what is inside it below that."""
    if isinstance(value, EventedDict):
        value._path = path
        for key, item in dict.items(value):
            _move(item, _make_path(path, key))
    elif isinstance(value, EventedList):
        value._path = path
        for index, item in enumerate(list.__iter__(value)):
            _move(item, _make_path(path, index))
    elif _tracked(value):
        object.__setattr__(value, "_event_path", path)
        for field in dataclasses.fields(value):
            _move(
                object.__getattribute__(value, field.name),
                _make_path(path, field.name),
            )


def _is_loose(value: object) -> bool:
    """Whether ``value`` was a part of a state and is not any more."""
    if not (isinstance(value, (EventedDict, EventedList)) or _tracked(value)):
        return False
    config = config_of(value)
    return config is not None and config.is_loose


def _release(value: Any) -> None:  # noqa: ANN401
    """The state no longer holds ``value``: what is done to it is not the state's."""
    if isinstance(value, EventedDict):
        value._config, value._within = value._config.loose, None
        for item in dict.values(value):
            _release(item)
    elif isinstance(value, EventedList):
        value._config, value._within = value._config.loose, None
        for item in list.__iter__(value):
            _release(item)
    elif _tracked(value):
        config = object.__getattribute__(value, "_event_config")
        object.__setattr__(value, "_event_config", config.loose)
        object.__setattr__(value, "_event_within", None)
        vars(value).pop("_event_reported", None)
        for field in dataclasses.fields(value):
            _release(object.__getattribute__(value, field.name))


def _claim(value: Any, config: StateConfig) -> Any:  # noqa: ANN401
    """``value`` as a part of the state of ``config``, its place still to be said.

    A state is a tree. What a state holds already (or what a view shows of it) is taken
    in as a copy, so a part is never in two places and always reports the right one. An
    instance that is in none, or was taken out, is itself the part from now on.
    """
    value = unwrapped(value)
    if isinstance(value, EventedDict) and value._config.is_loose:
        value._config = config
        for key, item in list(dict.items(value)):
            dict.__setitem__(value, key, _claim(item, config))
        return value
    if isinstance(value, dict):
        items = {key: _claim(item, config) for key, item in dict.items(value)}
        return EventedDict(items, config, "", None)
    if isinstance(value, EventedList) and value._config.is_loose:
        value._config = config
        for index, item in enumerate(list(list.__iter__(value))):
            list.__setitem__(value, index, _claim(item, config))
        return value
    if isinstance(value, list):
        return EventedList(
            [_claim(item, config) for item in list.__iter__(value)], config, "", None
        )
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        if _shown(value) or (_tracked(value) and not _is_loose(value)):
            value = _detached(value)
        # Before the class: another thread may write the instance the moment it is evented.
        object.__setattr__(value, "_event_config", config)
        if not _tracked(value):
            object.__setattr__(value, "_event_path", "")
            object.__setattr__(value, "_event_port", None)
            object.__setattr__(value, "_event_within", None)
            object.__setattr__(value, "__class__", _evented_class(type(value)))
        for field in dataclasses.fields(value):
            item = object.__getattribute__(value, field.name)
            object.__setattr__(value, field.name, _claim(item, config))
    return value


def _place(
    value: Any,  # noqa: ANN401
    config: StateConfig,
    path: str,
    port: ReturnPortInput | None,
    within: Any,  # noqa: ANN401
) -> None:
    """Say where a claimed part is: its path, its port, and the union it is inside."""
    if isinstance(value, (EventedDict, EventedList)):
        value._path, value._port, value._within = path, port, within
        items: Iterable[tuple[Any, Any]] = (
            dict.items(value)
            if isinstance(value, EventedDict)
            else enumerate(list.__iter__(value))
        )
    elif _tracked(value):
        object.__setattr__(value, "_event_path", path)
        object.__setattr__(value, "_event_port", port)
        object.__setattr__(value, "_event_within", within)
        items = [
            (field.name, object.__getattribute__(value, field.name))
            for field in dataclasses.fields(value)
        ]
    else:
        return
    inside = _inside(value)
    for key, item in items:
        child_port = _resolve_child_port(config, port, key)
        _place(item, config, _make_path(path, key), child_port, inside)


def _inside(part: Any) -> Any:  # noqa: ANN401
    """The value of a union port that what ``part`` holds is inside, if it is in one.

    Sent, such a value is wrapped to say which of the union's types it is, so nothing in
    it can be named by a path of its own: a change in it reports the whole value.
    """
    if isinstance(part, (EventedDict, EventedList)):
        within, port = part._within, part._port
    else:
        within, port = vars(part)["_event_within"], vars(part)["_event_port"]
    if within is None and port is not None and port.kind == PortKind.UNION:
        return part
    return within


def evented(obj: Any, declaration: StateDeclaration) -> Any:  # noqa: ANN401
    """Make ``obj`` an evented instance of the declared state, with a config of its own.

    What an agent does to a startup hook's return before adopting it. A plain
    instance of the class is nothing but a dataclass until then: the class is
    not changed by being registered, so this is where the rules of the app that
    adopts it are attached.
    """
    held_by = config_of(obj)
    if held_by is not None and held_by.publisher is None:
        _release(obj)  # no agent's (any more): taken as it is, not copied
    return make_evented(obj, StateConfig.for_declaration(declaration), "")


def adopt(obj: Any, publisher: StateHolder) -> Any:  # noqa: ANN401
    """An agent takes a state over: its patches go to ``publisher`` from now on.

    Returns the state as it is at that moment, plain: every change it does not hold yet
    is reported.
    """
    config = config_of(obj)
    if config is None:
        return obj
    with config.lock:
        config.publisher = publisher
        return _detached(obj, reporting=True)


def let_go(obj: Any) -> None:  # noqa: ANN401
    """The agent is done with a state: who still changes it reports nothing any more."""
    config = config_of(obj)
    if config is not None and not config.is_loose:
        with config.lock:
            _release(obj)
            config.publisher = None


def settle(obj: Any, task: str) -> None:  # noqa: ANN401
    """Report exactly what the task left within a tolerance of what was reported."""
    config = config_of(obj)
    if config is None or not config.withheld:
        return
    with config.updating():
        for key, (part, mutation) in list(config.withheld.items()):
            if mutation.correlation_id != task:
                continue
            del config.withheld[key]
            if config_of(part) is not config:
                continue
            if key[1] not in vars(part).get("_event_reported", {}):
                continue
            previous, config.active = config.active, mutation
            try:
                _report_field(part, key[1])
            finally:
                config.active = previous


def report_again(obj: Any, name: str) -> None:  # noqa: ANN401
    """Report a whole field of a state as it is now."""
    if config_of(obj) is not None:
        with _changing(obj):
            _report_field(obj, name)


def _report_field(part: Any, name: str) -> None:  # noqa: ANN401
    kept = vars(part)
    kept.get("_event_reported", {}).pop(name, None)
    config = kept["_event_config"]
    _publish_patch(
        part,
        _make_patch(
            op="replace",
            path=_make_path(kept["_event_path"], name),
            value=kept[name],
            old_value=None,
            port=_resolve_child_port(config, kept["_event_port"], name),
        ),
    )


def _publish_patch(part: Any, patch: Patch) -> None:  # noqa: ANN401
    """Publish a change made in ``part`` to the state's publisher, if an agent has
    adopted it.

    It is stamped with the task making the change, which is the mutation in
    progress (a task's write view), not something looked up. Its value is copied: the
    agent reads it later, when the state may have changed again, and those changes have
    patches of their own.
    """
    config = config_of(part)
    if config is None or config.publisher is None:
        return
    union = _inside(part)
    if union is not None:
        by = (
            (vars(union)["_event_path"], vars(union)["_event_port"])
            if _tracked(union)
            else (union._path, union._port)
        )
        patch = _make_patch(
            op="replace", path=by[0], value=union, old_value=None, port=by[1]
        )
    patch.value = _detached(patch.value, reporting=True)
    mutation = config.mutation
    patch.correlation_id = mutation.correlation_id
    if mutation.marks is not None:
        patch.lifecycle = mutation.marks.lifecycle
        patch.qualifiers = mutation.marks.qualifiers
    config.publish(patch)


def _resolve_child_port(
    config: StateConfig,
    parent_port: ReturnPortInput | None,
    key: str | int,
) -> ReturnPortInput | None:
    """Resolve the schema port for a direct child without walking a JSON path.

    A list's and a map's one child describes every item: an index or a key names no port.
    """
    if isinstance(key, int) or (parent_port and parent_port.kind == PortKind.DICT):
        return parent_port.children[0] if parent_port and parent_port.children else None

    search_scope = (
        config.definition.ports if parent_port is None else (parent_port.children or [])
    )
    return next((port for port in search_scope if port.key == key), None)


def _make_patch(
    *,
    op: str,
    path: str,
    value: object,
    old_value: object,
    port: ReturnPortInput | None,
) -> Patch:
    """Create a patch carrying the already resolved schema port."""
    return Patch(
        op=op,
        path=path,
        value=value,
        old_value=old_value,
        port=port,
    )


@contextlib.contextmanager
def _changing(part: Any) -> Iterator[StateConfig]:  # noqa: ANN401
    """Change ``part`` as (a part of) one update of the state it is in once the lock is
    held: it may have been taken out while this waited."""
    while True:
        config = cast(StateConfig, config_of(part))
        with config.updating():
            if config_of(part) is config:
                yield config
                return


def _one_update(method: Callable[..., Any]) -> Callable[..., Any]:
    """Make everything a container's method changes one update of its state."""

    @functools.wraps(method)
    def as_one(self: Any, *args: Any, **kwargs: Any) -> Any:  # noqa: ANN401
        with _changing(self):
            return method(self, *args, **kwargs)

    return as_one


# --- JSON Patch Compliant EventedDict (RFC 6902) ---

#: Bound to what a JSON Pointer segment can be: every key is handed to `_make_path`, so a
#: mapping keyed by anything else cannot be described as a patch path in the first place.
K = TypeVar("K", bound="str | int")
V = TypeVar("V")
_D = TypeVar("_D")
#: The fallback a caller hands to `pop`, which need not be one of the mapping's own values.
D = TypeVar("D")


class EventedDict(dict[K, V], Generic[K, V]):
    """A dictionary wrapper that emits JSON Patch operations on modification.

    Supports all standard dict mutation methods with proper JSON Patch semantics:
    - add: When a new key is added
    - remove: When a key is deleted
    - replace: When an existing key's value is changed (writing the same again is none)
    """

    _within: Any
    """The value of a union port this is inside of (see :func:`_inside`)."""

    def __new__(cls, data: Any = (), config: Any = None, *_: Any) -> Any:  # noqa: ANN401
        """Without a state it is a plain dict (``dataclasses.asdict`` makes one)."""
        return dict(data) if config is None else super().__new__(cls)

    def __init__(
        self,
        data: dict[K, V],
        config: StateConfig,
        path: str,
        port: ReturnPortInput | None,
    ) -> None:
        super().__init__(data)
        self._config = config
        self._path = path
        self._port = port
        self._within = None

    def __reduce_ex__(self, protocol: SupportsIndex) -> Any:  # noqa: ANN401
        """Copied or pickled, it is a plain dict."""
        return _detached(self).__reduce_ex__(protocol)

    @_one_update
    def __setitem__(self, key: K, value: V) -> None:
        full_path = _make_path(self._path, key)
        exists = key in self
        old_value = self.get(key) if exists else None
        store, report = _written(old_value, value) if exists else (True, True)
        if not store:
            return
        child_port = _resolve_child_port(self._config, self._port, key)

        # Wrap new complex objects so future changes are caught
        _release(old_value)
        value = make_evented(
            value, self._config, full_path, port=child_port, within=_inside(self)
        )

        super().__setitem__(key, value)
        if not report:
            return

        # JSON Patch: "add" for new keys, "replace" for existing
        op = "replace" if exists else "add"
        _publish_patch(
            self,
            _make_patch(
                op=op, path=full_path, value=value, old_value=old_value, port=child_port
            ),
        )

    @_one_update
    def __delitem__(self, key: K) -> None:
        full_path = _make_path(self._path, key)
        old_value = self[key]
        child_port = _resolve_child_port(self._config, self._port, key)

        super().__delitem__(key)
        _release(old_value)
        _publish_patch(
            self,
            _make_patch(
                op="remove",
                path=full_path,
                value=None,
                old_value=old_value,
                port=child_port,
            ),
        )

    @overload
    def pop(self, key: K, /) -> V: ...
    @overload
    def pop(self, key: K, default: V, /) -> V: ...
    @overload
    def pop(self, key: K, default: D, /) -> V | D: ...

    @_one_update
    def pop(self, key: K, /, *default: D) -> V | D:
        """Remove specified key and return the corresponding value.

        Emits a 'remove' patch if the key exists.
        """
        if key in self:
            full_path = _make_path(self._path, key)
            old_value = self[key]
            child_port = _resolve_child_port(self._config, self._port, key)
            result = super().pop(key)
            _release(result)
            _publish_patch(
                self,
                _make_patch(
                    op="remove",
                    path=full_path,
                    value=None,
                    old_value=old_value,
                    port=child_port,
                ),
            )
            return result
        elif default:
            return default[0]
        else:
            raise KeyError(key)

    @_one_update
    def popitem(self) -> tuple[K, V]:
        """Remove and return a (key, value) pair as a 2-tuple.

        Emits a 'remove' patch for the removed item.
        """
        key, value = super().popitem()
        _release(value)
        full_path = _make_path(self._path, key)
        child_port = _resolve_child_port(self._config, self._port, key)
        _publish_patch(
            self,
            _make_patch(
                op="remove",
                path=full_path,
                value=None,
                old_value=value,
                port=child_port,
            ),
        )
        return key, value

    @_one_update
    def clear(self) -> None:
        """Remove all items from the dictionary.

        Emits a 'remove' patch for each key.
        """
        keys = list(self.keys())
        for key in keys:
            del self[key]

    @overload
    def setdefault(
        self: "EventedDict[K, _D | None]", key: K, default: None = None
    ) -> _D | None: ...

    @overload
    def setdefault(self, key: K, default: V) -> V: ...

    @_one_update
    def setdefault(self, key: K, default: object = None) -> object:
        """Insert key with a value of default if key is not in the dictionary.

        Emits an 'add' patch only if the key was not present.
        """
        if key not in self:
            self[key] = cast(V, default)  # dict.setdefault stores None too
        return self[key]

    @_one_update
    def update(
        self,
        other: "SupportsKeysAndGetItem[K, V] | Iterable[tuple[K, V]] | None" = None,
        **kwargs: V,
    ) -> None:
        """Update the dictionary with key/value pairs.

        Emits 'add' or 'replace' patches for each key.
        """
        if other is not None:
            if hasattr(other, "keys"):
                mapping = cast("SupportsKeysAndGetItem[K, V]", other)
                for k in mapping.keys():
                    self[k] = mapping[k]
            else:
                for k, v in cast("Iterable[tuple[K, V]]", other):
                    self[k] = v
        for name, value in kwargs.items():
            # Keyword arguments are str by construction, which only satisfies K when K is str --
            # the same unsoundness typeshed confines to its `dict[str, V]` overload.
            self[cast("K", name)] = value

    def __ior__(self, other: Any) -> "EventedDict[K, V]":  # type: ignore[override]  # noqa: ANN401
        """Implement |= operator (dict's own changes the dict without a word)."""
        self.update(other)
        return self


# --- JSON Patch Compliant EventedList (RFC 6902) ---

T = TypeVar("T")
S = TypeVar("S")


class EventedList(list[T], Generic[T]):
    """A list wrapper that emits JSON Patch operations on modification.

    Supports all standard list mutation methods with proper JSON Patch semantics:
    - add: When an item is inserted (uses index or '/-' for append)
    - remove: When an item is deleted
    - replace: When an existing item is changed

    Per RFC 6902, the special path element '-' refers to the end of the array
    for 'add' operations.
    """

    _within: Any
    """The value of a union port this is inside of (see :func:`_inside`)."""

    def __new__(cls, iterable: Any = (), config: Any = None, *_: Any) -> Any:  # noqa: ANN401
        """Without a state it is a plain list (``dataclasses.asdict`` makes one)."""
        return list(iterable) if config is None else super().__new__(cls)

    def __init__(
        self,
        iterable: Iterable[T],
        config: StateConfig,
        path: str,
        port: ReturnPortInput | None,
    ) -> None:
        super().__init__(iterable)
        self._config = config
        self._path = path
        self._port = port
        self._within = None

    def __reduce_ex__(self, protocol: SupportsIndex) -> Any:  # noqa: ANN401
        """Copied or pickled, it is a plain list."""
        return _detached(self).__reduce_ex__(protocol)

    def _taken(self, item: T, index: int) -> T:
        """``item`` as the part of the state that is at ``index``."""
        return make_evented(
            item,
            self._config,
            _make_path(self._path, index),
            port=_resolve_child_port(self._config, self._port, index),
            within=_inside(self),
        )

    def _reindex_items(self, start_index: int) -> None:
        """Update the internal path references for items after a shift.

        This is necessary after insert/remove operations that shift indices.
        """
        for i in range(start_index, len(self)):
            _move(super().__getitem__(i), _make_path(self._path, i))

    def _slot(self, index: SupportsIndex) -> int:
        """The index a path can name: counted from the start, and there."""
        idx = index.__index__()
        if not -len(self) <= idx < len(self):
            raise IndexError("list index out of range")
        return idx % len(self)

    @overload
    def __setitem__(self, index: SupportsIndex, value: T) -> None: ...
    @overload
    def __setitem__(self, index: slice, value: Iterable[T]) -> None: ...

    @_one_update
    def __setitem__(self, index: SupportsIndex | slice, value: T | Iterable[T]) -> None:
        if isinstance(index, slice):
            # Expand slice assignment into the single-index primitives so the
            # emitted patches are valid RFC-6902 operations. As many values as
            # there were go slot by slot, and only what changed is reported;
            # otherwise remove the old slice (highest index first), then insert
            # the new values in order.
            indices = list(range(*index.indices(len(self))))
            new_values = list(cast("Iterable[T]", value))
            if index.step not in (None, 1) and len(indices) != len(new_values):
                raise ValueError(
                    f"attempt to assign sequence of size {len(new_values)} "
                    f"to extended slice of size {len(indices)}"
                )
            if len(indices) == len(new_values):
                self._put(dict(zip(indices, new_values, strict=True)))
                return
            for idx in reversed(indices):
                del self[idx]
            insert_at = indices[0] if indices else index.indices(len(self))[0]
            for offset, item in enumerate(new_values):
                self.insert(insert_at + offset, item)
        else:
            self._put({self._slot(index): cast("T", value)})

    def _put(self, new: dict[int, T]) -> None:
        """Write each of ``new`` at its index, and report what is another value there."""
        changes = {
            idx: (super(EventedList, self).__getitem__(idx), item)
            for idx, item in new.items()
        }
        writes = {idx: _written(old, item) for idx, (old, item) in changes.items()}
        # All that goes first: an item that only changes its slot is not a copy of itself.
        for idx, (old, _) in changes.items():
            if writes[idx][0]:
                _release(old)
        for idx, (old, item) in changes.items():
            store, report = writes[idx]
            if not store:
                continue
            taken = self._taken(item, idx)
            super().__setitem__(idx, taken)
            if report:
                _publish_patch(
                    self,
                    _make_patch(
                        op="replace",
                        path=_make_path(self._path, idx),
                        value=taken,
                        old_value=old,
                        port=_resolve_child_port(self._config, self._port, idx),
                    ),
                )

    @_one_update
    def __delitem__(self, index: SupportsIndex | slice) -> None:
        if isinstance(index, slice):
            # Handle slice deletion
            indices = sorted(range(*index.indices(len(self))), reverse=True)
            for idx in indices:
                del self[idx]
        else:
            idx = self._slot(index)
            full_path = _make_path(self._path, idx)
            old_value = self[idx]
            child_port = _resolve_child_port(self._config, self._port, idx)

            super().__delitem__(idx)
            _release(old_value)
            _publish_patch(
                self,
                _make_patch(
                    op="remove",
                    path=full_path,
                    value=None,
                    old_value=old_value,
                    port=child_port,
                ),
            )
            # Reindex items after the deleted position
            self._reindex_items(idx)

    @_one_update
    def append(self, item: T) -> None:
        """Append item to end of list.

        Per RFC 6902, uses '/-' to indicate appending to end of array.
        """
        # Use the special '-' path element for array append per RFC 6902
        append_path = f"{self._path}/-"

        # The actual index for the evented item's path reference
        actual_index = len(self)
        child_port = _resolve_child_port(self._config, self._port, actual_index)

        item = self._taken(item, actual_index)
        super().append(item)
        _publish_patch(
            self,
            _make_patch(
                op="add", path=append_path, value=item, old_value=None, port=child_port
            ),
        )

    @_one_update
    def insert(self, index: SupportsIndex, item: T) -> None:
        """Insert item before index.

        Emits an 'add' patch at the specified index.
        """
        # Normalize negative index
        idx = index.__index__()
        if idx < 0:
            idx = max(0, len(self) + idx)
        idx = min(idx, len(self))

        full_path = _make_path(self._path, idx)
        child_port = _resolve_child_port(self._config, self._port, idx)

        item = self._taken(item, idx)
        super().insert(idx, item)
        _publish_patch(
            self,
            _make_patch(
                op="add", path=full_path, value=item, old_value=None, port=child_port
            ),
        )
        # Reindex items after the inserted position
        self._reindex_items(idx + 1)

    @_one_update
    def extend(self, items: Iterable[T]) -> None:
        """Extend list by appending elements from the iterable.

        Emits an 'add' patch for each item.
        """
        for item in list(items):  # first: it may be this list
            self.append(item)

    @_one_update
    def pop(self, index: SupportsIndex = -1) -> T:  # type: ignore[override]
        """Remove and return item at index (default last).

        Emits a 'remove' patch.
        """
        # Convert to int
        idx: int = index.__index__() if hasattr(index, "__index__") else int(index)  # type: ignore
        # Normalize negative index
        if idx < 0:
            idx = len(self) + idx

        full_path = _make_path(self._path, idx)
        old_value = self[idx]
        child_port = _resolve_child_port(self._config, self._port, idx)

        result = super().pop(idx)
        _release(result)
        _publish_patch(
            self,
            _make_patch(
                op="remove",
                path=full_path,
                value=None,
                old_value=old_value,
                port=child_port,
            ),
        )
        # Reindex items after the removed position
        self._reindex_items(idx)
        return result

    @_one_update
    def remove(self, item: T) -> None:
        """Remove first occurrence of item.

        Emits a 'remove' patch at the item's index.
        """
        index = self.index(item)
        del self[index]

    @_one_update
    def clear(self) -> None:
        """Remove all items from list.

        Emits a 'remove' patch for each item, from end to start.
        """
        while len(self) > 0:
            self.pop()

    @_one_update
    def _reorder(self, operation: Callable[[], None]) -> None:
        """Run an in-place reordering and emit 'replace' patches for moved slots."""
        old_items = list(self)
        try:
            operation()
        finally:  # a sort that fails may have moved some already
            self._report_moved(old_items)

    def _report_moved(self, old_items: list[T]) -> None:
        for i in range(len(self)):
            if old_items[i] is not self[i] and not _same(old_items[i], self[i]):
                full_path = _make_path(self._path, i)
                _publish_patch(
                    self,
                    _make_patch(
                        op="replace",
                        path=full_path,
                        value=self[i],
                        old_value=old_items[i],
                        port=_resolve_child_port(self._config, self._port, i),
                    ),
                )
        self._reindex_items(0)

    def reverse(self) -> None:
        """Reverse list in place.

        Emits 'replace' patches for each changed position.
        """
        self._reorder(super().reverse)

    @overload
    def sort(
        self: "EventedList[SupportsRichComparison]",
        *,
        key: None = None,
        reverse: bool = False,
    ) -> None: ...
    @overload
    def sort(
        self, *, key: "Callable[[T], SupportsRichComparison]", reverse: bool = False
    ) -> None: ...

    def sort(
        self,
        *,
        key: "Callable[[T], SupportsRichComparison] | None" = None,
        reverse: bool = False,
    ) -> None:
        """Sort list in place.

        Emits 'replace' patches for each changed position.
        """

        def _sort() -> None:
            # `key=None` and `key=<callable>` are separate overloads on `list.sort`, so the two
            # cases are spelled out rather than passing an optional through one of them.
            if key is None:
                list.sort(cast("list[SupportsRichComparison]", self), reverse=reverse)
            else:
                super(EventedList, self).sort(key=key, reverse=reverse)

        self._reorder(_sort)

    @_one_update
    def __iadd__(self, other: Iterable[T]) -> "EventedList[T]":
        """Implement += operator."""
        self.extend(other)
        return self

    @_one_update
    def __imul__(self, n: SupportsIndex) -> "EventedList[T]":  # type: ignore[override]
        """Implement *= operator."""
        count = n.__index__() if hasattr(n, "__index__") else int(n)  # type: ignore
        if count <= 0:
            self.clear()
        else:
            original = _detached(self)
            for _ in range(count - 1):
                self.extend(_detached(original))  # each round has its own instances
        return self


# --- The Recursive Factory ---


def make_evented(
    obj: S,
    config: StateConfig,
    path: str = "",
    port: ReturnPortInput | None = None,
    within: Any = None,  # noqa: ANN401
) -> S:
    """``obj`` as the part of a state at ``path``: its dataclasses, dicts and lists, all
    the way down, report what is changed in them."""
    part = _claim(obj, config)
    _place(part, config, path, port, within)
    # An evented dict is a dict of the same items: still what came in.
    return cast(S, part)


_evented_classes: dict[type, type] = {}


def _evented_class(original: type) -> type:
    """The subclass that makes an instance of ``original`` report its changes: one per
    class, however many instances come and go."""
    cached = _evented_classes.get(original)
    if cached is not None:
        return cached

    names = frozenset(field.name for field in dataclasses.fields(original))
    tolerances = tolerances_of(original)

    def __new__(cls: type, *args: Any, **kwargs: Any) -> Any:  # noqa: ANN401, N807
        # A new instance is in no state (``dataclasses.replace(stage.at, x=1)``).
        return original(*args, **kwargs)

    def __reduce_ex__(self: Any, protocol: SupportsIndex) -> Any:  # noqa: ANN401, N807
        return _detached(self).__reduce_ex__(protocol)

    def __eq__(self: Any, other: object) -> bool:  # noqa: ANN401, N807
        # As the app's class says it: a dataclass is only equal to one of its own class.
        return _is_itself(self, other) or bool(_detached(self) == _detached(other))

    def __delattr__(self: Any, name: str) -> None:  # noqa: ANN401, N807
        if name in names:
            raise AttributeError(
                f"'{name}' is a field of a state: it always has a value"
            )
        super(evented_cls, self).__delattr__(name)

    def __setattr__(self: Any, name: str, value: object) -> None:  # noqa: ANN401, N807
        if name not in names:
            # Not a part of the state. A property's setter reports what it writes.
            super(evented_cls, self).__setattr__(name, value)
            return
        with _changing(self) as config:
            kept = vars(self)
            path = _make_path(kept["_event_path"], name)
            port = _resolve_child_port(config, kept["_event_port"], name)

            def taken(item: object) -> object:
                return make_evented(item, config, path, port, within=_inside(self))

            old_value = kept.get(name)
            store, report = _written(old_value, value)
            if not store:
                return
            _release(old_value)
            value = taken(value)
            try:
                super(evented_cls, self).__setattr__(name, value)
            except BaseException:  # frozen, or the class refuses it: the old one stays
                _release(value)
                object.__setattr__(self, name, taken(old_value))
                raise
            if not report or _withheld(self, name, old_value, value):
                return
            _publish_patch(
                self,
                _make_patch(
                    op="replace",
                    path=path,
                    value=value,
                    old_value=old_value,
                    port=port,
                ),
            )

    def _withheld(part: Any, name: str, old: object, new: object) -> bool:  # noqa: ANN401
        """Whether the change is too small to report (yet)."""
        tolerance = tolerances.get(name)
        if tolerance is None:
            return False
        config = vars(part)["_event_config"]
        reported = vars(part).setdefault("_event_reported", {})
        last = reported.pop(name, old)
        key = (id(vars(part)), name)
        config.withheld.pop(key, None)
        if not tolerance.covers(last, new):
            return False
        reported[name] = last
        if config.mutation.correlation_id is not None:
            config.withheld[key] = (part, config.mutation)
        return True

    evented_cls = type(
        f"Evented{original.__name__}",
        (original,),
        {
            "__new__": __new__,
            "__reduce_ex__": __reduce_ex__,
            "__eq__": __eq__,
            "__hash__": original.__hash__,
            "__setattr__": __setattr__,
            "__delattr__": __delattr__,
            "_is_evented_wrapper": True,
        },
    )
    return _evented_classes.setdefault(original, evented_cls)
