"""What the server is sent of a state, from its baseline on, is the state."""

import asyncio
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Annotated, Any

import jsonpatch
import pytest
from arkitekt_spec.declare.annotations import Tolerance
from arkitekt_spec.declare.app import AppRegistry

from arkitekt_runtime import messages
from arkitekt_runtime.agents.base import BaseAgent
from arkitekt_runtime.local import MemoryAgentTransport
from arkitekt_runtime.state.observable import Mutation
from arkitekt_runtime.state.write import write_view


@dataclass
class Plate:
    wells: list[int] = field(default_factory=list)


@dataclass
class Dish:
    radius: float = 1.0


@dataclass
class Stage:
    holds: Plate | Dish = field(default_factory=Plate)
    items: list[int] = field(default_factory=list)
    counts: dict[int, list[int]] = field(default_factory=dict)
    position: Annotated[float, Tolerance(0.05)] = 0.0


Started = tuple[BaseAgent, MemoryAgentTransport]


@asynccontextmanager
async def running(
    initial: Stage, prepare: Callable[[BaseAgent], None] | None = None
) -> AsyncIterator[Started]:
    registry = AppRegistry()
    registry.model(Plate)
    registry.model(Dish)
    registry.state(Stage)
    registry.startup(_starting_with(initial))
    transport = MemoryAgentTransport()
    agent = BaseAgent(name="wire", transport=transport, app_registry=registry)
    agent.collect_from_registry()
    if prepare is not None:
        prepare(agent)
    await agent.aactivate()
    try:
        yield agent, transport
    finally:
        await agent.atear_down()


def _starting_with(initial: Stage) -> Callable[[], Stage]:
    def start() -> Stage:
        return initial

    return start


def stage_of(started: Started) -> Stage:
    stage = started[0].states["Stage"]
    assert isinstance(stage, Stage)
    return stage


async def sent(started: Started) -> Any:  # noqa: ANN401
    """The state as whoever applies what was sent has it."""
    agent, transport = started
    assert agent._event_queue is not None
    await agent._event_queue.async_q.join()
    frames = [
        f
        for f in transport.sent
        if isinstance(f, (messages.SessionInit, messages.StateUpdate))
    ]
    baseline = frames[0]
    assert isinstance(baseline, messages.SessionInit), "the session opens first"
    state = baseline.states["Stage"]
    for update in frames[1:]:
        assert isinstance(update, messages.StateUpdate)
        ops = [op.model_dump() for op in update.ops]
        state = jsonpatch.apply_patch(state, ops)
    return state


async def now(started: Started) -> Any:  # noqa: ANN401
    agent, _ = started
    return await agent.ashrink_state("Stage", agent.states["Stage"])


async def test_a_change_inside_a_union_is_reported() -> None:
    async with running(Stage()) as started:
        stage = stage_of(started)
        assert isinstance(stage.holds, Plate)
        stage.holds.wells.append(1)
        stage.holds.wells.append(2)
        stage.holds = Dish()
        stage.holds.radius = 2.0
        assert await sent(started) == await now(started)
        assert (await sent(started))["holds"]["__value"]["radius"] == 2.0


async def test_a_change_during_the_start_is_counted_once() -> None:
    initial = Stage()

    def change_while_shrinking(agent: BaseAgent) -> None:
        shrink = agent.ashrink_state

        async def slow(interface: str, state: Any) -> Any:  # noqa: ANN401
            initial.items.append(1)
            await asyncio.sleep(0.01)
            shrunk = await shrink(interface, state)
            initial.items.append(2)
            return shrunk

        object.__setattr__(agent, "ashrink_state", slow)

    async with running(initial, change_while_shrinking) as started:
        assert (await sent(started))["items"] == [1, 2]


async def test_one_change_that_cannot_be_sent_does_not_spoil_what_follows() -> None:
    async with running(Stage(items=[1])) as started:
        items: list[Any] = stage_of(started).items
        items.append("not a number")
        items.append(3)
        await sent(started)
        items.remove("not a number")
        items.append(4)
        assert (await sent(started))["items"] == [1, 3, 4]


async def test_a_dict_keyed_by_numbers_is_keyed_by_strings_once_sent() -> None:
    async with running(Stage(counts={1: [1], 2: []})) as started:
        stage = stage_of(started)
        stage.counts[2].append(5)
        stage.counts[3] = [3]
        del stage.counts[1]
        assert await started[0].aread_states(["Stage"]) == {
            "Stage": {**await now(started), "counts": {"2": [5], "3": [3]}}
        }


async def test_a_state_of_an_earlier_run_reports_nothing() -> None:
    initial = Stage()
    async with running(initial) as (agent, transport):
        pass
    updates = len(transport.of_type(messages.StateUpdate))
    initial.position = 5.0  # as a thread of the app's that is still going would
    assert len(transport.of_type(messages.StateUpdate)) == updates


async def test_a_tolerance_holds_back_reports_but_not_the_state() -> None:
    async with running(Stage()) as started:
        agent, transport = started
        stage = stage_of(started)
        for _ in range(10):  # a drift: each step alone is nothing
            stage.position += 0.02
        reported = (await sent(started))["position"]
        assert len(transport.of_type(messages.StateUpdate)) == 3
        assert abs(reported - stage.position) <= 0.05
        assert stage.position == pytest.approx(0.2)


async def test_what_a_task_leaves_is_reported_exactly() -> None:
    async with running(Stage()) as started:
        agent, transport = started
        view = write_view(stage_of(started), Mutation(correlation_id="t"))
        view.position = 0.01
        view.position = 0.02
        await sent(started)
        assert transport.of_type(messages.StateUpdate) == []

        agent._settle_states("another")
        agent._settle_states("t")
        agent._settle_states("t")
        assert (await sent(started))["position"] == 0.02
        assert [u.task for u in transport.of_type(messages.StateUpdate)] == ["t"]


def test_a_tolerance_is_not_part_of_the_schema() -> None:
    @dataclass
    class Plain:
        position: float = 0.0

    @dataclass
    class Tolerant:
        position: Annotated[float, Tolerance(0.05)] = 0.0

    registry = AppRegistry()
    registry.state(Plain)
    registry.state(Tolerant)
    assert (
        registry.states["Plain"].definition.ports
        == registry.states["Tolerant"].definition.ports
    )
