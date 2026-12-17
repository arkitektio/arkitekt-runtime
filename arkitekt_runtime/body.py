"""The body of a movable agent (:class:`arkitekt_spec.declare.body.Body`), reported as ``POSE``."""

import contextlib
import logging
from collections.abc import AsyncIterator, Iterable, Iterator
from typing import TYPE_CHECKING

from arkitekt_spec.declare.body import Body
from arkitekt_spec.declare.geometry import Pose
from koil import unkoil

from arkitekt_runtime import messages

if TYPE_CHECKING:
    from arkitekt_runtime.agents.base import BaseAgent

logger = logging.getLogger(__name__)


class AgentBody(Body):
    """Reports where ``agent``'s body is, for ``task`` when one moves it."""

    def __init__(self, agent: "BaseAgent", task: str | None = None) -> None:
        self._agent = agent
        self._task = task
        # What a pose given meanwhile is part of: set while a `moving` block runs.
        self._moving = False
        self._to: Pose | None = None

    async def _asay(self, state: messages.PoseState, pose: Pose | None = None) -> None:
        moving = state is messages.PoseState.MOVING
        await self._agent.areport_pose(
            messages.PoseReport(
                pose=pose.matrix() if pose is not None else None,
                state=state,
                moving_to=self._to.matrix() if moving and self._to else None,
                task=self._task,
            )
        )

    async def _abegin(self, to: Pose | None) -> None:
        if self._moving:
            raise RuntimeError("It is moving already: end that move first.")
        self._moving, self._to = True, to
        await self._asay(messages.PoseState.MOVING)

    async def _aend(self, arrived: bool) -> None:
        to, self._moving, self._to = self._to, False, None
        if arrived:
            await self._asay(messages.PoseState.PLACED, to)
        else:
            await self._asay(messages.PoseState.UNSURE)

    async def aupdate_pose(self, pose: Pose) -> None:
        await self._asay(
            messages.PoseState.MOVING if self._moving else messages.PoseState.PLACED,
            pose,
        )

    def update_pose(self, pose: Pose) -> None:
        unkoil(self.aupdate_pose, pose)

    @contextlib.asynccontextmanager
    async def amoving(self, to: Pose | None = None) -> AsyncIterator[None]:
        await self._abegin(to)
        try:
            yield
        except BaseException:  # a cancelled drive stops somewhere on the way too
            with contextlib.suppress(Exception):
                await self._aend(arrived=False)
            raise
        await self._aend(arrived=True)

    @contextlib.contextmanager
    def moving(self, to: Pose | None = None) -> Iterator[None]:
        unkoil(self._abegin, to)
        try:
            yield
        except BaseException:
            try:
                unkoil(self._aend, False)
            except BaseException:  # the first one is what is raised
                logger.warning("Could not report the body unsure", exc_info=True)
            raise
        unkoil(self._aend, True)


def bodies(
    keys: Iterable[str], agent: object, task: str | None = None
) -> dict[str, AgentBody]:
    """The body for each parameter that asks for it: one, as an agent has one."""
    from arkitekt_runtime.agents.base import BaseAgent

    wanted = list(keys)
    if not wanted:
        return {}
    if not isinstance(agent, BaseAgent):
        raise TypeError(f"{type(agent).__name__} has no body to report.")
    body = AgentBody(agent, task)
    return dict.fromkeys(wanted, body)


__all__ = ["AgentBody", "bodies"]
