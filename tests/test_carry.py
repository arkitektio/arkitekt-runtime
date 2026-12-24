"""``arm.carry(holder, to_stage)`` names what the server binds; the robot gets it bound (RFC-2)."""

from types import SimpleNamespace
from typing import Any

import pytest
from arkitekt_spec.declare.declare import DeclaredAgentAction
from arkitekt_spec.declare.routes import MultiRoute, Route, Trajectory
from arkitekt_spec.declare.structures.registry import StructureRegistry
from arkitekt_spec.declare.things import Thing

from arkitekt_runtime.actors.dependency import AgentDependencyProxy, AgentMethodProxy
from arkitekt_runtime.structures.serialization.actor import expand_inputs
from tests.test_dependency_streams import WordsPostman


def carry(self: object, thing: Thing, route: Trajectory) -> None:
    """Carry."""


@pytest.mark.asyncio
async def test_a_carry_travels_by_name_and_arrives_bound() -> None:
    registry, postman = StructureRegistry(), WordsPostman()
    action: Any = DeclaredAgentAction(carry, "arm", "carry", registry, app="lab")
    arm = AgentMethodProxy(
        "arm",
        "carry",
        action,
        task=SimpleNamespace(assignment=None),  # type: ignore[arg-type]
        agent=SimpleNamespace(caller_postman=postman),  # type: ignore[arg-type]
        structure_registry=registry,
    )
    holder = AgentDependencyProxy.__new__(AgentDependencyProxy)
    holder._key = "holder"
    to_stage = Trajectory(route=Route("arm", "bench.left", "scope.stage"))

    await arm.acall(holder, route=to_stage)
    args = postman.calls[0]["args"]
    assert args["thing"] == {"__identifier": "@rekuest/thing", "object": "holder"}
    assert args["route"] == {
        "__identifier": "@rekuest/trajectory",
        "handle": None,
        "mover": "arm",
        "source": "bench.left",
        "target": "scope.stage",
    }

    bound = await expand_inputs(
        action.definition,
        {
            "thing": args["thing"] | {"object": "7"},
            "route": args["route"] | {"handle": "bench to stage"},
        },
        registry,
        SimpleNamespace(),  # type: ignore[arg-type]
    )
    assert bound["thing"].id == "7"
    assert bound["route"].handle == "bench to stage"

    # A route from wherever the holder is, for the holder alone.
    rack = MultiRoute(Route("arm", "bench.rack[*]", "scope.stage"))
    await arm.acall(holder, route=rack.of(holder))
    assert postman.calls[1]["args"]["route"]["source"] == "bench.rack[*]"
    other = AgentDependencyProxy.__new__(AgentDependencyProxy)
    other._key = "other"
    with pytest.raises(TypeError, match="hand over other"):
        await arm.acall(holder, route=rack.of(other))
