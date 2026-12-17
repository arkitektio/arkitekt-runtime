"""Locks a task asks for (RFC-2, Part 6c): another agent's, a thing's, a slot's."""

import asyncio
import logging
from types import TracebackType

from arkitekt_spec.declare.locks import Lock
from arkitekt_spec.declare.routes import Trajectory
from koil import unkoil
from koil.errors import ThreadCancelledError

from arkitekt_runtime import messages
from arkitekt_runtime.actors.types import LockRequester

logger = logging.getLogger(__name__)

#: A slot of the agent itself: ``self.gripper``.
OWN = "self."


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
            # A cancelled task says nothing any more: the server frees them as it ends.
            if isinstance(error, (asyncio.CancelledError, ThreadCancelledError)):
                return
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
    """One thing from one slot (``was``) into another (``going``): the locks that takes, and
    where the thing is. ``keep`` is asked for as well when the robot goes on with it."""

    def __init__(
        self,
        mover: "AgentMover",
        route: Trajectory,
        thing: str,
        was: str,
        going: str,
        locks: RequestedLocks,
        keep: RequestedLocks | None = None,
    ) -> None:
        self._mover, self._route, self._thing = mover, route, thing
        self._was, self._going = was, going
        self._locks, self._keep = locks, keep

    async def _abegin(self) -> None:
        await self._locks.atake()
        if self._keep is not None:
            try:  # it has them already: they outlast the others
                await self._keep.atake()
            except BaseException:
                await self._locks.agive()
                raise
        await self._mover.asay(self._thing, messages.PoseState.MOVING, self._going)

    async def _aend(self, arrived: bool) -> None:
        where: tuple[messages.PoseState, str | None]
        if not self._route.left:
            where = messages.PoseState.PLACED, self._was
        elif arrived:
            where = messages.PoseState.PLACED, self._going
        else:
            where = messages.PoseState.UNSURE, None
        try:
            await self._mover.asay(self._thing, *where)
        finally:
            try:
                await self._locks.agive()
            finally:
                await self._mover.aleft(self._thing, where[1], self._keep)

    async def __aenter__(self) -> None:
        await self._abegin()

    async def __aexit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        trace: TracebackType | None,
    ) -> None:
        if error is None:
            return await self._aend(True)
        try:  # a cancelled move stops somewhere on the way too
            await self._aend(False)
        except Exception:  # the first one is what is raised
            logger.warning("Could not report where the thing is", exc_info=True)

    def __enter__(self) -> None:
        unkoil(self._abegin)

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        trace: TracebackType | None,
    ) -> None:
        if error is None:
            return unkoil(self._aend, True)
        try:
            unkoil(self._aend, False)
        except BaseException:
            logger.warning("Could not report where the thing is", exc_info=True)


class AgentMover:
    """Moves things for ``task`` along the route it was handed (``route.moving(thing)``, or
    ``route.taking(thing, into="gripper")`` and ``route.putting(thing)``)."""

    def __init__(self, agent: LockRequester, task: str) -> None:
        self._agent = agent
        self._task = task
        #: What the robot has in a slot of its own: that slot, and the locks it keeps meanwhile.
        self._has: dict[str, tuple[str, RequestedLocks]] = {}

    def _locks(self, *slots: str, thing: str | None = None) -> RequestedLocks:
        refs = [messages.LockRef(slot=slot) for slot in slots]
        if thing is not None:
            refs.insert(0, messages.LockRef(agent=thing, key="moving"))
        return RequestedLocks(self._agent, self._task, tuple(refs))

    async def asay(
        self, thing: str, state: messages.PoseState, slot: str | None
    ) -> None:
        await self._agent.areport_placement(
            messages.Placement(task=self._task, thing=thing, state=state, slot=slot)
        )

    async def aleft(
        self, thing: str, slot: str | None, keep: RequestedLocks | None
    ) -> None:
        """A step ended with ``thing`` in ``slot``: the robot goes on with it only in its own."""
        has = self._has.pop(thing, None) or (keep and (OWN, keep))
        if has and slot is not None and slot.startswith(OWN):
            self._has[thing] = (slot, has[1])
        elif has:
            await has[1].agive()

    def _not_yet(self, thing: object) -> str:
        key = str(getattr(thing, "id", thing))
        if key in self._has:
            raise RuntimeError(
                f"It is in {self._has[key][0]} already: `route.putting(thing)` is next."
            )
        return key

    def moving(self, route: Trajectory, thing: object) -> _Move:
        key, source, target = self._not_yet(thing), route["source"], route["target"]
        locks = self._locks(source, target, thing=key)
        return _Move(self, route, key, source, target, locks)

    def taking(self, route: Trajectory, thing: object, into: str) -> _Move:
        key, source = self._not_yet(thing), route["source"]
        own = OWN + into.removeprefix(OWN)
        locks, keep = self._locks(source, own, thing=key), self._locks(own, thing=key)
        return _Move(self, route, key, source, own, locks, keep)

    def putting(self, route: Trajectory, thing: object) -> _Move:
        key, target = str(getattr(thing, "id", thing)), route["target"]
        if key not in self._has:
            raise RuntimeError(
                "It was not taken: `with route.taking(thing, into=...)` comes first."
            )
        return _Move(self, route, key, self._has[key][0], target, self._locks(target))


__all__ = ["AgentMover", "LockRefused", "RequestedLocks"]
