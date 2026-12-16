"""What ``Register`` carries is the whole declaration: a field ``AgentDeclaration`` lacks is
dropped without a word, and the agent registers without it."""

import pytest
from arkitekt_spec.actions import ImplementAgentInput
from arkitekt_spec.declare.geometry import Extent, Pose

from arkitekt_runtime.agents.base import BaseAgent
from arkitekt_runtime.local import MemoryAgentTransport
from arkitekt_runtime.messages import AgentDeclaration


def test_register_has_a_field_for_everything_an_agent_declares() -> None:
    assert set(ImplementAgentInput.model_fields) <= set(AgentDeclaration.model_fields)


@pytest.mark.asyncio
async def test_register_carries_slots_and_footprint() -> None:
    agent = BaseAgent(transport=MemoryAgentTransport(), name="Test")
    agent.app_registry.footprint(Extent("40 cm", "45 cm", "40 cm"))
    agent.app_registry.slot("insert", pose=Pose("0 m", "25 cm", "10 cm"))

    declaration = (await agent.aget_handshake_params()).declaration

    assert [slot["name"] for slot in declaration.slots or ()] == ["insert"]
    assert declaration.footprint == pytest.approx([0.4, 0.45, 0.4])
