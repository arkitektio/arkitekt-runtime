"""``bind=`` pins dependencies to agents; ``Bind`` also names their slots otherwise (RFC-2)."""

from arkitekt_runtime.invoke import Bind, _bound


def test_a_bind_carries_the_slot_names_a_plain_agent_does_not() -> None:
    bench, rack = _bound({"bench": Bind("12", slots={"left": "tray_a"}), "rack": "7"})
    assert bench.model_dump(mode="json", by_alias=True, exclude_none=True)[
        "mappedAgents"
    ] == [
        {"key": "bench", "agent": "12", "slots": [{"name": "left", "slot": "tray_a"}]}
    ]
    assert rack.mapped_agents[0].slots is None
