"""Which fields of a state are reported only once they changed enough (``Tolerance``)."""

import dataclasses
from typing import Annotated, Any, get_args, get_origin, get_type_hints

from arkitekt_spec.declare.annotations import Tolerance

__all__ = ["tolerances_of"]


def tolerances_of(cls: type[Any]) -> dict[str, Tolerance]:
    """The tolerance each field of a dataclass is annotated with, where it is with one."""
    try:
        hints = get_type_hints(cls, include_extras=True)
    except Exception:  # noqa: BLE001 - a name only its own function knows: take what is resolved
        hints = {field.name: field.type for field in dataclasses.fields(cls)}
    found: dict[str, Tolerance] = {}
    for field in dataclasses.fields(cls):
        for marker in _markers(hints.get(field.name)):
            if isinstance(marker, Tolerance):
                found[field.name] = marker
    return found


def _markers(hint: object) -> list[object]:
    """What annotates ``hint``, also inside a union (``Annotated[float, ...] | None``)."""
    if get_origin(hint) is Annotated:
        return [*get_args(hint)[1:], *_markers(get_args(hint)[0])]
    if get_origin(hint) in (list, dict, tuple, set):
        return []
    return [marker for arg in get_args(hint) for marker in _markers(arg)]
