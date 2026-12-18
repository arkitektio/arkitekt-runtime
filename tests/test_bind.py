"""``bind=`` pins dependencies to agents; ``Bind`` also names what they call otherwise (RFC-2)."""

from arkitekt_runtime.invoke import Bind, _bound


def test_a_bind_carries_the_slot_names_a_plain_agent_does_not() -> None:
    named = Bind("12", slots={"left": "tray_a"}, locks={"motion": "axes"})
    bound = _bound({"bench": named, "rack": "7"})
    assert bound is not None
    bench, rack = bound
    assert bench.model_dump(mode="json", by_alias=True, exclude_none=True)[
        "mappedAgents"
    ] == [
        {
            "key": "bench",
            "agent": "12",
            "slots": [{"name": "left", "slot": "tray_a"}],
            "locks": [{"name": "motion", "lock": "axes"}],
        }
    ]
    assert rack.mapped_agents[0].slots is None
