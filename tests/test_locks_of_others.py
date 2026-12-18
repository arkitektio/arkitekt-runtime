"""Locks across agents (RFC-2, Part 6c): lending one's own, asking for others', moving a thing."""

import asyncio
from types import SimpleNamespace
from typing import Any

import pytest
from arkitekt_spec.actions import (
    LockDefinitionInput,
    LockImplementationInput,
    ThingDesignInput,
)
from arkitekt_spec.declare.declare import DeclaredAgentProtocol
from arkitekt_spec.declare.routes import Trajectory
from arkitekt_spec.declare.structures.registry import StructureRegistry
from arkitekt_spec.declare.things import Thing

from arkitekt_runtime import messages
from arkitekt_runtime.actors.dependency import AgentDependencyProxy
from arkitekt_runtime.actors.helper import AssignmentHelper
from arkitekt_runtime.agents.base import BaseAgent
from arkitekt_runtime.agents.lock import LockGroup, TaskLock
from arkitekt_runtime.local import MemoryAgentTransport
from arkitekt_runtime.locks import AgentMover, LockRefused, RequestedLocks
from arkitekt_runtime.task import Task


def _knows_locks(agent: BaseAgent) -> None:
    agent._backend_features = frozenset({messages.FEATURE_LOCKS})
    definition = LockDefinitionInput(key="motion", description="")
    lock = LockImplementationInput(key="motion", definition=definition)
    agent.locks["motion"] = TaskLock(agent, lock)


def _said(transport: MemoryAgentTransport) -> list[tuple[str, str | None]]:
    return [
        (m.model_dump(mode="json")["type"], m.task)
        for m in transport.sent
        if isinstance(m, (messages.Lock, messages.Unlock, messages.Waiting))
    ]


@pytest.mark.asyncio
async def test_a_lent_lock_queues_with_the_agents_own_tasks(
    agent: BaseAgent, transport: MemoryAgentTransport
) -> None:
    _knows_locks(agent)
    lock = agent.locks["motion"]
    ask = messages.RequestLock(key="motion", task="run")
    back = messages.RequestUnlock(key="motion", task="run")

    async with LockGroup([lock], "own"):
        await agent.process(ask)
        await asyncio.sleep(0.01)
        assert _said(transport) == []  # its own use is its own business
    await asyncio.sleep(0.01)
    assert _said(transport) == [("LOCK", "run")]

    # What the run calls passes, the last of it before the lock is back.
    async with LockGroup([lock], "below", {"motion": "run"}):
        await agent.process(back)
        await agent.process(ask)
        await asyncio.sleep(0.01)
        assert _said(transport) == [("LOCK", "run")]
        own = asyncio.create_task(lock.acquire("own"))
        await asyncio.sleep(0.01)
    await asyncio.wait_for(own, 1)
    await lock.release("own")
    await asyncio.sleep(0.01)
    assert [kind for kind, _ in _said(transport)] == [
        "LOCK",
        "WAITING",
        "UNLOCK",
        "WAITING",
        "LOCK",
    ]
    assert lock.lent_to == "run"


@pytest.mark.asyncio
async def test_a_new_process_takes_what_was_lent(agent: BaseAgent) -> None:
    _knows_locks(agent)
    held = [messages.HeldLock(key="motion", task="run")]
    await agent._akeep_lent(held)
    assert agent.locks["motion"].lent_to == "run"
    await agent.locks["motion"].take_back("run")
    await agent._akeep_lent(held)  # a reconnect of the same process: it knows better
    assert agent.locks["motion"].lent_to is None


async def _answered(
    agent: BaseAgent, transport: MemoryAgentTransport, error: str | None
) -> messages.RequestLocks:
    watcher = transport.watch()
    try:
        while not transport.of_type(messages.RequestLocks):
            await watcher.get()
    finally:
        transport.unwatch(watcher)
    (request,) = transport.of_type(messages.RequestLocks)
    await agent.process(
        messages.LocksResponse(request=request.id, task=request.task, error=error)
    )
    return request


@pytest.mark.asyncio
@pytest.mark.parametrize("ends", ["there", "unsure", "stayed"])
async def test_moving_takes_the_locks_and_says_where_the_thing_is(
    agent: BaseAgent, transport: MemoryAgentTransport, ends: str
) -> None:
    _knows_locks(agent)
    route = Trajectory(handle="a", source="3", target="7")
    route.moved_by(AgentMover(agent, "t"))
    thing: Any = SimpleNamespace(id="12")
    answering = asyncio.create_task(_answered(agent, transport, None))

    try:
        async with route.amoving(thing):
            if ends != "there":
                if ends == "stayed":
                    route.stayed()
                raise ValueError(ends)
    except ValueError:
        pass

    request = await answering
    assert request.locks == [
        messages.LockRef(agent="12", key="moving"),
        messages.LockRef(slot="3"),
        messages.LockRef(slot="7"),
    ]
    assert [(p.state, p.slot) for p in transport.of_type(messages.Placement)] == [
        ("MOVING", "7"),
        {
            "there": ("PLACED", "7"),
            "unsure": ("UNSURE", None),
            "stayed": ("PLACED", "3"),
        }[ends],
    ]
    assert [r.request for r in transport.of_type(messages.ReleaseLocks)] == [request.id]


@pytest.mark.asyncio
@pytest.mark.parametrize("ends", ["there", "unsure", "stayed"])
async def test_it_takes_a_thing_into_its_gripper_and_puts_it_down(
    agent: BaseAgent, transport: MemoryAgentTransport, ends: str
) -> None:
    _knows_locks(agent)
    asked: list[str] = []

    async def grant() -> None:
        while True:
            for request in transport.of_type(messages.RequestLocks):
                if request.id not in asked:
                    asked.append(request.id)
                    answer = messages.LocksResponse(
                        request=request.id, task=request.task
                    )
                    await agent.process(answer)
            await asyncio.sleep(0)

    def given_back() -> list[int]:
        return [
            asked.index(r.request) for r in transport.of_type(messages.ReleaseLocks)
        ]

    route = Trajectory(handle="a", source="3", target="7")
    route.moved_by(AgentMover(agent, "t"))
    thing: Any = SimpleNamespace(id="12")
    with pytest.raises(RuntimeError, match="not taken"):
        route.putting(thing)
    granting = asyncio.create_task(grant())
    async with route.taking(thing, into="gripper"):
        pass
    # The source slot is free, the thing still its own.
    assert given_back() == [0]
    with pytest.raises(RuntimeError, match="self.gripper already"):
        route.taking(thing, into="gripper")
    try:
        async with route.putting(thing):
            if ends == "stayed":
                route.stayed()
            if ends == "unsure":
                raise ValueError(ends)
    except ValueError:
        pass
    granting.cancel()

    moving, own = (
        messages.LockRef(agent="12", key="moving"),
        messages.LockRef(slot="self.gripper"),
    )
    assert [r.locks for r in transport.of_type(messages.RequestLocks)] == [
        [moving, messages.LockRef(slot="3"), own],
        [moving, own],
        [messages.LockRef(slot="7")],
    ]
    assert given_back() == ([0, 2] if ends == "stayed" else [0, 2, 1])
    assert [(p.state, p.slot) for p in transport.of_type(messages.Placement)] == [
        ("MOVING", "self.gripper"),
        ("PLACED", "self.gripper"),
        ("MOVING", "7"),
        {
            "there": ("PLACED", "7"),
            "unsure": ("UNSURE", None),
            "stayed": ("PLACED", "self.gripper"),
        }[ends],
    ]


@pytest.mark.asyncio
async def test_a_refused_lock_raises_why(
    agent: BaseAgent, transport: MemoryAgentTransport
) -> None:
    refs = [messages.LockRef(agent="12", key="moving")]
    with pytest.raises(LockRefused, match="older"):
        await agent.arequest_locks("t", refs)
    _knows_locks(agent)
    asking = asyncio.create_task(agent.arequest_locks("t", refs))
    await _answered(agent, transport, "holder is not in bench.left: put it there.")
    with pytest.raises(LockRefused, match="put it there"):
        await asking


class Plate(Thing):
    """A plate."""


@pytest.mark.asyncio
async def test_a_run_keeps_a_thing_it_depends_on(
    agent: BaseAgent, transport: MemoryAgentTransport
) -> None:
    _knows_locks(agent)
    registry = StructureRegistry()
    assign = messages.Assign(
        task="run",
        action="1",
        implementation="1",
        interface="load",
        args={},
        user="u",
        org="o",
    )
    plate = AgentDependencyProxy(
        "plate",
        DeclaredAgentProtocol(Plate, registry, thing=ThingDesignInput(label="plate")),
        task=Task(AssignmentHelper.model_construct(assignment=assign, actor=None)),
        agent=agent,
        structure_registry=registry,
    )

    async def keep() -> None:
        moving = plate.moving
        assert isinstance(moving, RequestedLocks)
        async with moving:
            pass

    keeping = asyncio.create_task(keep())
    request = await _answered(agent, transport, None)
    await keeping
    (wanted,) = request.locks
    assert (wanted.dependency, wanted.key) == ("plate", "moving")
