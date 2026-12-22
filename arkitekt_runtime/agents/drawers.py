"""What an agent holds in memory: how much, and for which run."""

from __future__ import annotations

import dataclasses
from collections import Counter
from collections.abc import Iterable, Mapping
from typing import Any

from arkitekt_spec.actions import ActionArgumentInput
from arkitekt_spec.declare.descriptors import agent_number
from arkitekt_spec.declare.structures.types import FullFilledMemoryStructure

_MIB = 1024 * 1024


class MemoryLimitError(Exception):
    """An app holds as much in memory as its ``memory_limit`` allows."""


@dataclasses.dataclass(frozen=True)
class Drawer:
    """A shelved value, as the agent accounts for it."""

    identifier: str
    value: int
    """The object's ``id``: two drawers of one object take its memory once."""
    size: int | None
    """In bytes, measured when it was shelved. Unknown for a type that does not say."""
    run: str | None
    """The root task it was made under, if any."""


def size_of(structure: FullFilledMemoryStructure | None, value: object) -> int | None:
    """How many bytes ``value`` takes: by the type's ``size``, else its ``nbytes``."""
    if structure is not None and structure.size is not None:
        return int(structure.size(value))
    size = getattr(value, "nbytes", None)
    return size if isinstance(size, int) else None


def check_limit(
    memory_limit: ActionArgumentInput,
    new: Drawer,
    held: Iterable[Drawer],
    hardware: Mapping[str, Any],
) -> None:
    """Refuse ``new`` if the shelve would then hold more than the app's ``memory_limit``.

    A limit that reads hardware this agent does not know of itself is not tested, and a
    value of unknown size is not counted.

    Raises:
        MemoryLimitError: Saying what is held, and which run made most of it.
    """
    limit = agent_number(memory_limit, hardware)
    if limit is None or new.size is None:
        return
    objects = {drawer.value: drawer for drawer in held}
    if new.value in objects:
        return
    total = sum(drawer.size or 0 for drawer in objects.values())
    if total + new.size <= limit * _MIB:
        return
    error = (
        f"No room for another {new.identifier} ({_said(new.size)}): this app holds "
        f"{_said(total)} in memory, and its memory_limit is {_said(limit * _MIB)}."
    )
    runs: Counter[str] = Counter()
    for drawer in objects.values():
        if drawer.run is not None:
            runs[drawer.run] += drawer.size or 0
    if runs:
        run, size = runs.most_common(1)[0]
        error += (
            f" {_said(size)} of that was made in workflow {run}: call task.collect(...) "
            "there on what it no longer needs."
        )
    raise MemoryLimitError(error)


def _said(size: float) -> str:
    """A size as a person reads it."""
    for unit in ("bytes", "KiB", "MiB"):
        if size < 1024:
            return f"{size:.0f} {unit}" if unit == "bytes" else f"{size:.1f} {unit}"
        size /= 1024
    return f"{size:.1f} GiB"
