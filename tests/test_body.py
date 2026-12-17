"""What a movable agent says of its body while it drives."""

import pytest
from arkitekt_spec.declare.geometry import Pose

from arkitekt_runtime import messages
from arkitekt_runtime.body import AgentBody


class _Agent:
    def __init__(self) -> None:
        self.said: list[messages.PoseReport] = []

    async def areport_pose(self, report: messages.PoseReport) -> None:
        self.said.append(report)


async def test_a_move_ends_placed_or_unsure() -> None:
    agent = _Agent()
    body = AgentBody(agent, "7")  # type: ignore[arg-type]
    there = Pose(x="2 m")

    async with body.amoving(to=there):
        await body.aupdate_pose(Pose(x="1 m"))
    with pytest.raises(RuntimeError):
        async with body.amoving():
            raise RuntimeError("stuck")

    assert [report.state for report in agent.said] == [
        "MOVING",
        "MOVING",
        "PLACED",
        "MOVING",
        "UNSURE",
    ]
    begin, on_the_way, arrived = agent.said[:3]
    assert begin.pose is None and begin.moving_to == there.matrix()
    assert on_the_way.pose == Pose(x="1 m").matrix()
    assert arrived.pose == there.matrix() and arrived.moving_to is None
    assert "pose" not in begin.model_dump()
