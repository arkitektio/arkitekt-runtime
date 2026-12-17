"""No-Docker checks for what the agent does with each inbound message.

These run a real ``BaseAgent`` message loop against
:class:`arkitekt_runtime.local.MemoryAgentTransport`, which is the first fake able to
drive it (the pre-existing ones had no ``areceive``). That is what makes the routing in
``BaseAgent.process`` testable rather than merely inspectable.
"""

import asyncio
import json
from collections.abc import AsyncIterator

import pytest
from arkitekt_spec.declare.agents.errors import AgentException
from arkitekt_spec.declare.agents.hooks.registry import StartupHookReturns
from arkitekt_spec.declare.app import AppRegistry

from arkitekt_runtime import messages
from arkitekt_runtime.agents.base import BaseAgent
from arkitekt_runtime.local import MemoryAgentTransport


@pytest.fixture()
def transport() -> MemoryAgentTransport:
    return MemoryAgentTransport()


@pytest.fixture()
def agent(transport: MemoryAgentTransport) -> BaseAgent:
    """A bare agent with its own registry, so nothing leaks between tests."""
    return BaseAgent(
        name="routing-test", transport=transport, app_registry=AppRegistry()
    )


async def _run_loop(agent: BaseAgent) -> AsyncIterator[None]:
    """Drive process() over the transport stream, as aloop does."""
    async for message in agent.transport.areceive():
        await agent.process(message)
        yield


async def _pump(agent: BaseAgent, count: int) -> None:
    """Process exactly `count` inbound messages."""
    loop = _run_loop(agent)
    for _ in range(count):
        await asyncio.wait_for(loop.__anext__(), timeout=2.0)


async def _ended(agent: BaseAgent, task: str) -> None:
    """Wait for a task that is stopped beside the loop to be over."""
    for _ in range(200):
        if task not in agent.running_assignments:
            return
        await asyncio.sleep(0.01)
    raise AssertionError(f"Task {task} is still running")


def _errors(transport: MemoryAgentTransport) -> list[str]:
    return [c.error for c in transport.of_type(messages.Critical)]


@pytest.mark.asyncio
async def test_interrupt_for_an_unknown_task_does_not_kill_the_agent(
    agent: BaseAgent, transport: MemoryAgentTransport
) -> None:
    """An Interrupt used to reach process()'s `else` and raise AgentException.

    That exception unwinds the message consumer and tears the whole agent down, so a
    single interrupt escalation against this agent would take the process's other work
    with it. ``escalate_to_interrupt`` is public API all through the call surface, and
    ``Interrupted`` was already listed as a terminal report the agent retains -- so the
    report path was designed and only the inbound half was missing.
    """
    transport.feed(messages.Interrupt(task="not-a-task"))

    await _pump(agent, 1)

    # Like a Cancel for an unknown task: neither a crash nor a verdict. This agent knows
    # nothing of the task, so it ends nothing; the backend learns by asking.
    assert not _errors(transport), (
        "nothing is said about a task this agent does not have"
    )


@pytest.mark.asyncio
async def test_a_cancelled_task_unwinds_before_its_end_is_reported(
    agent: BaseAgent, transport: MemoryAgentTransport
) -> None:
    """What a task does on its way out (a ``finally`` putting things back) is still its
    own: it is recorded, and before the end. Reported first, the end closed the task
    and its cleanup was refused."""
    from arkitekt_runtime.task import Task

    started = asyncio.Event()

    async def atidy(x: int, task: Task) -> int:
        """Block until cancelled, then say so."""
        try:
            started.set()
            await asyncio.sleep(60)
        finally:
            await task.aprogress(99, "put back")
        return x

    agent.app_registry.register(atidy)
    agent.collect_from_registry()
    transport.feed(
        messages.Assign(
            task="task-1",
            interface="atidy",
            args={"x": 1},
            implementation="impl-1",
            action="action-1",
            reference="ref-1",
            user="user-1",
            org="org-1",
        )
    )
    await _pump(agent, 1)
    await asyncio.wait_for(started.wait(), timeout=2.0)

    transport.feed(messages.Cancel(task="task-1"))
    await _pump(agent, 1)
    await _ended(agent, "task-1")

    said = [
        m.message if isinstance(m, messages.Progress) else type(m).__name__
        for m in transport.sent
        if isinstance(m, (messages.Progress, messages.Cancelled))
    ]
    assert said[-2:] == ["put back", "Cancelled"], said


@pytest.mark.asyncio
async def test_the_loop_goes_on_while_a_cancelled_task_unwinds(
    agent: BaseAgent, transport: MemoryAgentTransport
) -> None:
    """A workflow on its way out waits for the end of what it called, which comes in
    through the loop. Awaited there, the cancel waited for itself."""
    started, news = asyncio.Event(), asyncio.Event()

    async def awaits_news(x: int) -> int:
        """On its way out, wait for something the loop brings."""
        try:
            started.set()
            await asyncio.sleep(60)
        finally:
            await news.wait()
        return x

    async def brings_news(x: int) -> int:
        """What the loop brings."""
        news.set()
        return x

    agent.app_registry.register(awaits_news)
    agent.app_registry.register(brings_news)
    agent.collect_from_registry()

    def assign(task: str, interface: str) -> messages.Assign:
        return messages.Assign(
            task=task,
            interface=interface,
            args={"x": 1},
            implementation="impl-1",
            action="action-1",
            reference=task,
            user="user-1",
            org="org-1",
        )

    transport.feed(assign("task-1", "awaits_news"))
    await _pump(agent, 1)
    await asyncio.wait_for(started.wait(), timeout=2.0)

    transport.feed(messages.Cancel(task="task-1"))
    transport.feed(messages.Interrupt(task="task-1"))
    transport.feed(assign("task-2", "brings_news"))
    # Not by a timeout of its own: stopping a task swallows a cancellation.
    reading = asyncio.create_task(_pump(agent, 3))
    read, _ = await asyncio.wait({reading}, timeout=1.0)
    assert read, "the loop waits for the cancelled task"
    await _ended(agent, "task-1")

    assert [m.task for m in transport.of_type(messages.Cancelled)] == ["task-1"]
    assert not transport.of_type(messages.Interrupted), "one end is enough"


@pytest.mark.asyncio
async def test_interrupt_reaches_the_actor_and_reports_interrupted(
    agent: BaseAgent, transport: MemoryAgentTransport
) -> None:
    """A running task is stopped and reported as Interrupted, mirroring Cancel."""
    started = asyncio.Event()

    def slow(x: int) -> int:
        """A function that blocks so there is something to interrupt."""
        raise NotImplementedError

    async def aslow(x: int) -> int:
        """Block until interrupted."""
        started.set()
        await asyncio.sleep(60)
        return x

    agent.app_registry.register(
        aslow,
    )
    agent.collect_from_registry()

    assign = messages.Assign(
        task="task-1",
        interface="aslow",
        args={"x": 1},
        implementation="impl-1",
        action="action-1",
        reference="ref-1",
        user="user-1",
        org="org-1",
    )
    transport.feed(assign)
    await _pump(agent, 1)
    await asyncio.wait_for(started.wait(), timeout=2.0)

    assert agent.running_assignments.get("task-1"), (
        "the agent should record which actor is running the task"
    )

    transport.feed(messages.Interrupt(task="task-1"))
    await _pump(agent, 1)
    await _ended(agent, "task-1")

    interrupted = transport.of_type(messages.Interrupted)
    assert interrupted, f"expected an Interrupted report, got {transport.sent}"
    assert interrupted[0].task == "task-1"
    assert "task-1" not in agent.running_assignments, (
        "a terminal report must clear the running-assignment record"
    )


@pytest.mark.asyncio
async def test_lock_transitions_are_reported_to_the_backend(
    agent: BaseAgent, transport: MemoryAgentTransport
) -> None:
    """Every agent reports locks now, not just the FastAPI one.

    These were silent no-ops on ``BaseAgent``, so the socket agent acquiring a lock told the
    backend nothing. NOTE: no integration test acquires a lock, so this emission is
    covered here but not against a real server.
    """
    await agent.alock("mylock", "task-1")
    await agent.aunlock("mylock")

    locks = transport.of_type(messages.Lock)
    unlocks = transport.of_type(messages.Unlock)
    assert [(m.key, m.task) for m in locks] == [("mylock", "task-1")]
    assert [m.key for m in unlocks] == ["mylock"]


@pytest.mark.asyncio
async def test_lock_reporting_survives_a_dead_socket(agent: BaseAgent) -> None:
    """A lock must stay acquirable when the backend cannot be told about it.

    Mutual exclusion comes from the local TaskLock, so a failed report is logged rather
    than raised -- otherwise an unreachable backend would stop the app from running work
    it can serialise perfectly well on its own.
    """

    agent.transport = _DeadSocket()

    # Must not raise.
    await agent.alock("mylock", "task-1")
    await agent.aunlock("mylock")


class _DeadSocket(MemoryAgentTransport):
    """A transport whose socket has gone away underneath it."""

    async def asend(self, message: messages.FromAgentMessage) -> None:
        """Fail the way a lost connection does."""
        raise ConnectionResetError("socket is gone")


@pytest.mark.asyncio
async def test_teardown_cancels_in_flight_actor_work(
    agent: BaseAgent, transport: MemoryAgentTransport
) -> None:
    """Assignments must not outlive the agent that owns them.

    Teardown used to loop over a ``managed_actor_tasks`` dict that was never populated,
    so in-flight work was abandoned mid-flight and the backend never heard about it.
    """
    started = asyncio.Event()
    cancelled = asyncio.Event()

    async def blocker(x: int) -> int:
        """Run until cancelled, recording that it was."""
        started.set()
        try:
            await asyncio.sleep(60)
        except asyncio.CancelledError:
            cancelled.set()
            raise
        return x

    agent.app_registry.register(
        blocker,
    )
    agent.collect_from_registry()

    transport.feed(
        messages.Assign(
            task="task-1",
            interface="blocker",
            args={"x": 1},
            implementation="impl-1",
            action="action-1",
            reference="ref-1",
            user="user-1",
            org="org-1",
        )
    )
    await _pump(agent, 1)
    await asyncio.wait_for(started.wait(), timeout=2.0)

    await agent.atear_down()

    assert cancelled.is_set(), "teardown must cancel the actor's in-flight assignment"
    assert _errors(transport), (
        "the backend must be told the assignment was cancelled by the application"
    )


class _WatchedAgent(BaseAgent):
    """An agent whose backend notices that it is gone and decides what becomes of its tasks."""

    leaves_stopped_tasks_to_backend = True


@pytest.mark.asyncio
async def test_teardown_says_nothing_for_tasks_a_backend_watches_over(
    transport: MemoryAgentTransport,
) -> None:
    """A process that is merely restarted must not end a task its backend would carry on.

    Such an agent stops its work without a word: its backend finds the process gone and
    does with each task what its caller asked for (a workflow goes on in the next one).
    A ``Critical`` from here would end the task first.
    """
    agent = _WatchedAgent(
        name="watched", transport=transport, app_registry=AppRegistry()
    )
    started = asyncio.Event()
    cancelled = asyncio.Event()

    async def blocker(x: int) -> int:
        """Run until cancelled, recording that it was."""
        started.set()
        try:
            await asyncio.sleep(60)
        except asyncio.CancelledError:
            cancelled.set()
            raise
        return x

    agent.app_registry.register(blocker)
    agent.collect_from_registry()
    transport.feed(
        messages.Assign(
            task="task-1",
            interface="blocker",
            args={"x": 1},
            implementation="impl-1",
            action="action-1",
            reference="ref-1",
            user="user-1",
            org="org-1",
        )
    )
    await _pump(agent, 1)
    await asyncio.wait_for(started.wait(), timeout=2.0)

    await agent.atear_down()

    assert cancelled.is_set(), "the work is stopped all the same"
    assert not _errors(transport), "and nothing is said of how it ended"
    assert "task-1" not in agent.managed_assignments


@pytest.mark.asyncio
async def test_teardown_is_not_hung_by_an_actor_that_ignores_cancellation(
    agent: BaseAgent,
) -> None:
    """A misbehaving actor must not be able to stall shutdown forever."""

    class _Stubborn:
        id = "stubborn"

        async def acancel(self) -> None:
            await asyncio.sleep(60)

    agent.managed_actors["stubborn"] = _Stubborn()  # type: ignore[assignment]
    agent.actor_cancel_timeout = 0.05

    await asyncio.wait_for(agent.atear_down(), timeout=2.0)


@pytest.mark.asyncio
async def test_probe_flag_on_an_assign_is_visible_to_the_agent(
    agent: BaseAgent, transport: MemoryAgentTransport
) -> None:
    """The backend marks probe invocations; the client used to drop the flag.

    ``Message`` does not forbid extra inputs, so ``probe`` was silently discarded and a
    probe was indistinguishable from a normal task -- even though locks and
    sub-assignment are unavailable under one.
    """
    assign = messages.Assign(
        task="p-1",
        interface="x",
        args={},
        implementation="impl-1",
        action="action-1",
        reference="ref-1",
        user="user-1",
        org="org-1",
        probe=True,
    )
    assert assign.probe is True

    # And it survives a round trip through the wire encoding.
    revived = messages.Assign(**json.loads(assign.model_dump_json()))
    assert revived.probe is True

    assert (
        messages.Assign(
            task="t-1",
            interface="x",
            args={},
            implementation="impl-1",
            action="action-1",
            reference="ref-1",
            user="user-1",
            org="org-1",
        ).probe
        is False
    ), "a normal assign must default to not-a-probe"


@pytest.mark.asyncio
async def test_session_init_opens_the_session_with_its_baseline_states(
    agent: BaseAgent, transport: MemoryAgentTransport
) -> None:
    """Startup must announce the session, not just snapshot into a session nobody opened.

    The backend opens the session row and records these snapshots as its baseline. The
    agent used to send a StateSnapshot here instead, which the backend accepted without
    ever learning a session had begun.
    """
    agent._current_shrunk_states["Board"] = {"count": 0}

    await agent.ainit_states(hook_return=StartupHookReturns(states={}, contexts={}))

    inits = transport.of_type(messages.SessionInit)
    assert len(inits) == 1, f"expected one SessionInit, got {transport.sent}"
    assert inits[0].session_id == agent.current_session
    assert inits[0].states == {"Board": {"count": 0}}
    assert not transport.of_type(messages.StateSnapshot), (
        "the baseline goes out as SessionInit, not as a second StateSnapshot"
    )


@pytest.mark.asyncio
async def test_a_completed_task_is_not_reported_as_still_running(
    agent: BaseAgent, transport: MemoryAgentTransport
) -> None:
    """The agent must not claim finished work is alive.

    ``_running_asyncio_tasks`` was only ever pruned on the explicit Cancel/Interrupt
    paths, so a task that simply ran to completion stayed in it forever and
    ``acheck_task`` kept answering True. That is the answer the backend gets when it
    inquires about liveness after a reconnect, so the two disagreed about what was
    running — and the map leaked an entry per assignment besides.
    """

    async def quick(x: int) -> int:
        """Finish immediately."""
        return x

    agent.app_registry.register(
        quick,
    )
    agent.collect_from_registry()

    transport.feed(
        messages.Assign(
            task="task-1",
            interface="quick",
            args={"x": 1},
            implementation="impl-1",
            action="action-1",
            reference="ref-1",
            user="user-1",
            org="org-1",
        )
    )
    await _pump(agent, 1)

    actor = agent.managed_actors["quick"]
    # Completed is emitted from inside the body, so the done callback that prunes
    # runs a tick later; wait for the task itself to retire.
    for _ in range(50):
        if transport.of_type(messages.Completed) and not actor.has_running_tasks():
            break
        await asyncio.sleep(0)
    assert transport.of_type(messages.Completed), "the task should have completed"

    assert not await actor.acheck_task("task-1"), (
        "a task that ran to completion must not report as still running"
    )
    assert not actor.has_running_tasks(), (
        "the task map must not keep growing with finished work"
    )
    assert "task-1" not in agent.managed_assignments, (
        "a terminal report must retire the assignment the agent is managing"
    )


@pytest.mark.asyncio
async def test_awaiting_init_fails_when_the_stream_ends_first(
    agent: BaseAgent, transport: MemoryAgentTransport
) -> None:
    """A transport that closes before ``Init`` is not an acknowledged connection.

    ``aconnect`` must raise, not return, or the caller runs on an agent that is
    not registered anywhere (and its assignments wait forever).
    """
    agent._receiver = transport.areceive().__aiter__()
    agent._consume_task = asyncio.create_task(agent._aconsume_messages())
    transport.close_stream()

    with pytest.raises(AgentException, match="closed before"):
        await asyncio.wait_for(agent._await_acknowledged(), timeout=1)
    assert not agent._connected_event.is_set()


@pytest.mark.asyncio
async def test_awaiting_init_surfaces_what_the_consumer_raised(
    agent: BaseAgent, transport: MemoryAgentTransport
) -> None:
    """The consumer's own failure (kicked, a protocol error) is what ``aconnect`` reports."""
    agent._receiver = transport.areceive().__aiter__()
    agent._consume_task = asyncio.create_task(agent._aconsume_messages())
    transport.feed(messages.ProtocolError(error="does not fit the catalog"))

    with pytest.raises(AgentException, match="refused this agent's registration"):
        await asyncio.wait_for(agent._await_acknowledged(), timeout=1)
