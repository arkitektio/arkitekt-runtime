"""Runtime locks shared between actors of one agent.

This is the single home of the lock logic: ``TaskLock`` is the per-key lock
(one per registered lock schema, owned by the agent) and ``LockGroup`` is the
set of ``TaskLock``s an assignment must hold while it runs, acquired through
:meth:`rekuest.actors.base.Actor.sync_context`.

Deadlock invariants
-------------------

1. **Global ordering** — ``LockGroup`` sorts its locks by ``lock_key`` before
   acquiring, so any two assignments acquiring overlapping key sets always take
   them in the same order. AB/BA cycles between actors are therefore
   impossible, no matter in which order the keys were declared.
2. **Ordering across mechanisms** — an actor with ``concurrency="serial"``
   acquires its private serial lock *before* the shared keys (see
   ``Actor.sync_context``). The serial lock is never contended outside its
   actor and a waiter on it holds nothing, so it cannot participate in a
   cycle; shared keys are only held while an assignment actually runs, never
   while it is queued behind its actor.
3. **Non-reentrancy** — ``asyncio.Lock`` is not reentrant. An assignment that
   holds key ``K`` and calls — directly or via a dependency — another
   implementation on the same agent that also requires ``K`` will deadlock.
   The same applies to a ``"serial"`` actor calling itself.
4. **Lent locks** — a task of another agent may have a lock (:meth:`TaskLock.lend`): it
   queues with this agent's own tasks. A task that runs below the one it was lent to
   passes, taking turns with the others below it, and the lock is back only once the
   last of them is through.
5. **Network calls while holding** — ``agent.alock``/``aunlock`` are awaited
   while the local ``asyncio.Lock`` is held so the server observes lock and
   unlock events in their true order. Every failure path must release the
   local lock; ``TaskLock.acquire`` and ``TaskLock.release`` guarantee this.
"""

import asyncio
import logging
from collections.abc import Mapping
from types import TracebackType
from typing import TYPE_CHECKING, TypeVar

from arkitekt_spec.actions import LockImplementationInput

if TYPE_CHECKING:
    from arkitekt_runtime.actors.types import LockHost

logger = logging.getLogger(__name__)


class _Loan:
    """A lock given to a task of another agent, and the turns of the tasks below that one."""

    def __init__(self, task: str) -> None:
        self.task = task
        self.turns = asyncio.Lock()
        self.user: str | None = None


class TaskLock:
    """A named lock shared by all implementations that declare its key.

    Wraps a local ``asyncio.Lock`` and tells the agent who has it (``agent.alock``/``aunlock``)
    and who waits for it (``agent.areport_waiting``).
    """

    def __init__(self, agent: "LockHost", lock: "LockImplementationInput") -> None:
        self.agent = agent
        self.lock = asyncio.Lock()
        self.lock_key = lock.definition.key
        self.locking_task: str | None = None
        self.definition = lock.definition
        self._loan: _Loan | None = None

    @property
    def lent_to(self) -> str | None:
        """The task of another agent that has it."""
        return self._loan.task if self._loan else None

    async def _await(self, lock: asyncio.Lock, task: str, held_by: str | None) -> None:
        """Take ``lock`` for a task of this agent, saying so if it has to wait."""
        if not lock.locked():
            await lock.acquire()
            return
        await self.agent.areport_waiting(task, self.lock_key, held_by)
        await lock.acquire()
        try:
            await self.agent.areport_waiting(task)
        except BaseException:
            lock.release()
            raise

    async def acquire(self, task: str, above: str | None = None) -> None:
        """Acquire the lock for a task and notify the agent. ``above`` is the task over it that
        this lock was lent to, if one has it.

        If notifying the agent fails, the local lock is released again so the
        key cannot be left held forever (deadlock invariant 5).
        """
        while above is not None and (loan := self._loan) and loan.task == above:
            await self._await(loan.turns, task, loan.user)
            if self._loan is loan:
                loan.user = task
                return
            loan.turns.release()  # given back meanwhile: it waits like any other
        await self._await(self.lock, task, self.locking_task)
        try:
            self.locking_task = task
            await self.agent.alock(self.definition.key, task)
        except BaseException:
            self.locking_task = None
            self.lock.release()
            raise

    async def release(self, task: str | None = None) -> None:
        """Notify the agent and release the lock ``task`` has.

        The agent is notified while the local lock is still held so the server
        sees lock/unlock events in their true order; the local lock is released
        even if the notification fails (deadlock invariant 5).
        """
        loan = self._loan
        if loan is not None and loan.user == task:
            loan.user = None
            loan.turns.release()
            return
        holder, self.locking_task = self.locking_task, None
        try:
            await self.agent.aunlock(self.lock_key, holder)
        finally:
            self.lock.release()

    async def lend(self, task: str) -> None:
        """Give it to ``task``, another agent's, once it is free."""
        await self.lock.acquire()
        self.locking_task, self._loan = task, _Loan(task)

    async def take_back(self, task: str) -> None:
        """Have it back from ``task``, once nothing below that task uses it."""
        loan = self._loan
        if loan is None or loan.task != task:
            return
        async with loan.turns:
            if self._loan is not loan:
                return
            self.locking_task, self._loan = None, None
            self.lock.release()


_LockGroupT = TypeVar("_LockGroupT", bound="LockGroup")


class LockGroup:
    """The set of task locks an assignment holds while it runs.

    Acquires the locks in sorted key order (deadlock invariant 1) and releases
    them in reverse. Use as an async context manager.
    """

    def __init__(
        self,
        locks: list[TaskLock],
        task_id: str,
        above: Mapping[str, str] | None = None,
    ) -> None:
        """Initialize the LockGroup.

        Args:
            locks: The TaskLock instances to acquire.
            task_id: The ID of the task acquiring them.
            above: The locks a task above this one has (its ``held_locks``), by key.
        """
        self.locks = locks
        self.task_id = task_id
        self.above = above or {}
        self._acquired_locks: list[TaskLock] = []

    async def acquire(self: _LockGroupT) -> _LockGroupT:
        """Acquire all locks in sorted key order.

        Returns:
            LockGroup: This group, with all locks held.
        """
        for lock in sorted(self.locks, key=lambda x: x.lock_key):
            await lock.acquire(self.task_id, self.above.get(lock.lock_key))
            self._acquired_locks.append(lock)
        return self

    async def release(self) -> None:
        """Release all acquired locks in reverse order.

        Best-effort: a failing release does not leave the remaining keys held.
        """
        for lock in reversed(self._acquired_locks):
            try:
                await lock.release(self.task_id)
            except Exception:
                logger.exception("Failed to release lock %s", lock.lock_key)
        self._acquired_locks.clear()

    async def __aenter__(self: _LockGroupT) -> _LockGroupT:
        """Acquire all locks (sorted) and return the group."""
        try:
            return await self.acquire()
        except BaseException:
            await self.release()
            raise

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        """Release all acquired locks."""
        await self.release()
