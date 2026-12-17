"""Locks a task asks for (RFC-2, Part 6c): another agent's, a thing's, a slot's."""

import contextlib
import logging
from collections.abc import AsyncIterator, Iterator
from types import TracebackType

from arkitekt_spec.declare.locks import Lock
from arkitekt_spec.declare.routes import Trajectory
from koil import unkoil

from arkitekt_runtime import messages
from arkitekt_runtime.actors.types import LockRequester

logger = logging.getLogger(__name__)


class LockRefused(Exception):
    """A lock cannot be had: the reason, as a person should read it."""


class RequestedLocks(Lock):
    """Locks ``task`` asks for when it enters the block, and gives back when it leaves."""

    def __init__(
        self, agent: LockRequester, task: str, refs: tuple[messages.LockRef, ...]
    ) -> None:
        self._agent = agent
        self._task = task
        self._refs = refs
        self._request: str | None = None

    def together(self, others: tuple[Lock, ...]) -> "RequestedLocks":
        refs = list(self._refs)
        for other in others:
            if not isinstance(other, RequestedLocks):
                raise TypeError(
                    f"{other!r} is no lock of one of the task's dependencies."
                )
            refs.extend(other._refs)
        return RequestedLocks(self._agent, self._task, tuple(dict.fromkeys(refs)))

    async def atake(self) -> None:
        """Wait until the task has them all."""
        if self._request is not None:
            raise RuntimeError("These locks are taken already: leave that block first.")
        self._request = await self._agent.arequest_locks(self._task, self._refs)

    async def agive(self) -> None:
        """Give them back."""
        request, self._request = self._request, None
        if request is not None:
            await self._agent.arelease_locks(self._task, request)

    def __enter__(self) -> None:
        unkoil(self.atake)

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        trace: TracebackType | None,
    ) -> None:
        try:
            unkoil(self.agive)
        except BaseException:
            if error is None:
                raise
            logger.warning("Could not give the locks back", exc_info=True)

    async def __aenter__(self) -> None:
        await self.atake()

    async def __aexit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        trace: TracebackType | None,
    ) -> None:
        await self.agive()


class _Move:
    """One thing on its way along one route: its lock and the target slot's, and where it is."""

    def __init__(
        self, agent: LockRequester, task: str, route: Trajectory, thing: object
    ) -> None:
        self._agent, self._task, self._route = agent, task, route
        self._thing = str(getattr(thing, "id", thing))
        self._locks = RequestedLocks(
            agent,
            task,
            (
                messages.LockRef(agent=self._thing, key="moving"),
                messages.LockRef(slot=route["target"]),
            ),
        )

    async def _asay(self, state: messages.PoseState, slot: str | None) -> None:
        await self._agent.areport_placement(
            messages.Placement(
                task=self._task, thing=self._thing, state=state, slot=slot
            )
        )

    async def abegin(self) -> None:
        await self._locks.atake()
        await self._asay(messages.PoseState.MOVING, self._route["target"])

    async def aend(self, arrived: bool) -> None:
        try:
            if not self._route.left:
                await self._asay(messages.PoseState.PLACED, self._route["source"])
            elif arrived:
                await self._asay(messages.PoseState.PLACED, self._route["target"])
            else:
                await self._asay(messages.PoseState.UNSURE, None)
        finally:
            await self._locks.agive()


class AgentMover:
    """Moves things for ``task`` along the routes it was handed (``route.moving(thing)``)."""

    def __init__(self, agent: LockRequester, task: str) -> None:
        self._agent = agent
        self._task = task

    @contextlib.asynccontextmanager
    async def amoving(self, route: Trajectory, thing: object) -> AsyncIterator[None]:
        move = _Move(self._agent, self._task, route, thing)
        await move.abegin()
        try:
            yield
        except BaseException:  # a cancelled move stops somewhere on the way too
            with contextlib.suppress(Exception):
                await move.aend(arrived=False)
            raise
        await move.aend(arrived=True)

    @contextlib.contextmanager
    def moving(self, route: Trajectory, thing: object) -> Iterator[None]:
        move = _Move(self._agent, self._task, route, thing)
        unkoil(move.abegin)
        try:
            yield
        except BaseException:
            try:
                unkoil(move.aend, False)
            except BaseException:  # the first one is what is raised
                logger.warning("Could not report the thing unsure", exc_info=True)
            raise
        unkoil(move.aend, True)


__all__ = ["AgentMover", "LockRefused", "RequestedLocks"]
