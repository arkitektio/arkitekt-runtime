"""What ``Register`` carries is the whole declaration: a field ``AgentDeclaration`` lacks is
dropped without a word, and the agent registers without it."""

import pytest
from arkitekt_spec.actions import DescriptorOperator, ImplementAgentInput
from arkitekt_spec.declare.app import AppRegistry
from arkitekt_spec.declare.geometry import Extent, Pose
from arkitekt_spec.declare.task import StateRequirement

from arkitekt_runtime.agents.base import BaseAgent
from arkitekt_runtime.local import MemoryAgentTransport
from arkitekt_runtime.messages import AgentDeclaration


def test_register_has_a_field_for_everything_an_agent_declares() -> None:
    assert set(ImplementAgentInput.model_fields) <= set(AgentDeclaration.model_fields)


@pytest.mark.asyncio
async def test_register_carries_slots_and_footprint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Whether the app has the anchor and the state is the app's test.
    monkeypatch.setattr(AppRegistry, "_check_moving_slots", lambda *_: None)
    agent = BaseAgent(transport=MemoryAgentTransport(), name="Test")
    agent.app_registry.footprint(Extent("40 cm", "45 cm", "40 cm"))
    agent.app_registry.slot("insert", pose=Pose("0 m", "25 cm", "10 cm"))
    at_load = StateRequirement(
        state="Stage",
        path="/position",
        operator=DescriptorOperator.EQUALS,
        value="load",
    )
    agent.app_registry.slot(
        "stage", pose=Pose(y="20 cm"), anchor="stage", reachable_when=[at_load]
    )

    declaration = (await agent.aget_handshake_params()).declaration

    assert declaration is not None and declaration.slots is not None
    insert, stage = declaration.slots
    assert insert["name"] == "insert"
    assert stage["anchor"] == "stage"
    assert stage["reachable_when"] == [
        {"state": "Stage", "path": "/position", "operator": "EQUALS", "value": "load"}
    ]
    assert declaration.footprint == pytest.approx([0.4, 0.45, 0.4])
