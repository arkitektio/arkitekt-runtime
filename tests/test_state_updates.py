"""What is reported of a state's changes: nothing when nothing changed, and otherwise
enough, and in the right place, for whoever applies it to have the state.
"""

import dataclasses
from collections.abc import Callable
from typing import Any

import jsonpatch
import pytest
from arkitekt_spec.actions import StateDefinitionInput

from arkitekt_runtime.state.observable import (
    Mutation,
    StateConfig,
    adopt,
    make_evented,
)
from arkitekt_runtime.state.write import write_view


@dataclasses.dataclass
class Point:
    x: float = 0.0
    tags: list[str] = dataclasses.field(default_factory=list)


@dataclasses.dataclass
class Stage:
    on: Any = 1
    at: Point = dataclasses.field(default_factory=Point)
    points: list[Point] = dataclasses.field(default_factory=list)
    numbers: list[float] = dataclasses.field(default_factory=list)
    named: dict[str, Any] = dataclasses.field(default_factory=dict)

    @property
    def x(self) -> float:
        return self.at.x

    @x.setter
    def x(self, value: float) -> None:
        self.at.x = value


class Recorder:
    def __init__(self) -> None:
        self.patches: list[Any] = []

    def publish_update(self, interface: str, patches: Any) -> None:  # noqa: ANN401
        self.patches.extend(patches)


def plain(value: Any) -> Any:  # noqa: ANN401
    if dataclasses.is_dataclass(value):
        return {
            field.name: plain(getattr(value, field.name))
            for field in dataclasses.fields(value)
        }
    if isinstance(value, dict):
        return {key: plain(item) for key, item in value.items()}
    if isinstance(value, list):
        return [plain(item) for item in value]
    return value


def adopted(stage: Stage) -> tuple[Stage, Recorder]:
    config = StateConfig(
        state_name="Stage", definition=StateDefinitionInput(ports=(), name="Stage")
    )
    state, recorder = make_evented(stage, config, ""), Recorder()
    adopt(state, recorder)
    return state, recorder


def a_stage() -> Stage:
    return Stage(
        at=Point(1.0, ["a"]),
        points=[Point(1.0), Point(2.0, ["b"]), Point(3.0)],
        numbers=[1.0, 2.0, float("nan")],
        named={"k": 1, "in": {"deep": [1]}},
    )


def test_writing_what_is_there_reports_nothing() -> None:
    state, recorder = adopted(a_stage())
    for writer in (state, write_view(state, Mutation(correlation_id="t"))):
        writer.on = 1
        writer.at = Point(1.0, ["a"])
        writer.numbers[0] = 1.0
        writer.numbers[:] = [1.0, 2.0, float("nan")]
        writer.points = [Point(1.0), Point(2.0, ["b"]), Point(3.0)]
        writer.named["k"] = 1
        writer.named.update({"k": 1, "in": {"deep": [1]}})
        writer.at = writer.at
        writer.numbers += []
    assert recorder.patches == []


def test_what_only_looks_the_same_is_reported() -> None:
    changed_in_place = bytearray(b"a")
    state, recorder = adopted(Stage(on=1, named={"raw": changed_in_place}))
    state.on = True
    changed_in_place[0] = 0
    state.named["raw"] = changed_in_place
    assert [patch.path for patch in recorder.patches] == ["/on", "/named/raw"]


def test_an_equal_instance_is_the_state_from_then_on() -> None:
    """The app keeps the instance it stored, and changes the state through it."""
    state, recorder = adopted(a_stage())
    mine, second = Point(1.0, ["a"]), Point(2.0, ["b"])
    state.at = mine
    state.points[1] = second
    assert recorder.patches == []

    mine.x = 5.0
    second.x = 6.0
    assert [(p.path, p.value) for p in recorder.patches] == [
        ("/at/x", 5.0),
        ("/points/1/x", 6.0),
    ]
    assert (state.at.x, state.points[1].x) == (5.0, 6.0)


def _fill_a_list_just_stored(state: Stage) -> None:
    state.numbers = []
    state.numbers.append(1.0)
    state.named["new"] = []
    state.named["new"].append(1)


def _count_from_the_end(state: Stage) -> None:
    state.numbers[-1] = 9.0
    del state.numbers[-2]


def _change_what_moved_up(state: Stage) -> None:
    state.points.pop(0)
    state.points[0].tags.append("moved")


def _change_what_was_reordered(state: Stage) -> None:
    state.points.reverse()
    state.points[0].x = 7.0
    state.points[:] = [state.points[2], state.points[0], state.points[1]]
    state.points[0].tags.append("first")


def _store_one_part_in_two_places(state: Stage) -> None:
    state.at = state.points[1]
    state.at.x = 8.0
    state.points[1].tags.append("still here")


def _merge_and_double(state: Stage) -> None:
    state.named |= {"k": 2, "z": 3}
    state.numbers.extend(state.numbers)


def _write_through_a_property(state: Stage) -> None:
    state.x = 4.0


@pytest.mark.parametrize(
    "change",
    [
        _fill_a_list_just_stored,
        _count_from_the_end,
        _change_what_moved_up,
        _change_what_was_reordered,
        _store_one_part_in_two_places,
        _merge_and_double,
        _write_through_a_property,
    ],
)
def test_whoever_applies_the_updates_has_the_state(
    change: Callable[[Stage], None],
) -> None:
    """As a task writes. The updates are applied at the end, as the agent's queue may."""
    state, recorder = adopted(dataclasses.replace(a_stage(), numbers=[1.0, 2.0, 3.0]))
    followed = plain(state)

    change(write_view(state, Mutation(correlation_id="t")))

    assert recorder.patches
    for patch in recorder.patches:
        operation = {"op": patch.op, "path": patch.path}
        if patch.op != "remove":
            operation["value"] = plain(patch.value)
        followed = jsonpatch.apply_patch(followed, [operation])
    assert followed == plain(state)
