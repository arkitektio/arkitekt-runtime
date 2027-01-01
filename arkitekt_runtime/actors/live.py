"""A blok a task shows live (``with ui.progress(done=0) as live: live.update(done=1)``).

Entering sends the ``Inform`` under a name of the task's own; what changes goes out as an
``InformUpdate`` of that name, and leaving sends the last one with how it ended. Changes are
merged until they are sent: at most one frame every :data:`INTERVAL`, and none while the server
is gone, so a fast loop or a long outage costs one frame of the newest state.
"""

import asyncio
import concurrent.futures
import logging
from collections.abc import Awaitable, Callable
from types import TracebackType
from typing import Any

from arkitekt_spec.declare.live import Live
from arkitekt_spec.declare.structures.registry import StructureRegistry
from arkitekt_spec.declare.targets import SerializableDefinition
from arkitekt_spec.declare.task import TaskBlok
from koil import unkoil
from koil.context import shielded
from koil.errors import ThreadCancelledError

from arkitekt_runtime import messages
from arkitekt_runtime.actors.helper import AssignmentHelper
from arkitekt_runtime.state.gate import TaskClosedError
from arkitekt_runtime.structures.serialization.shrink import ashrink_arg

logger = logging.getLogger("arkitekt.task")

INTERVAL = 0.25
"""The least time between two updates of one blok, in seconds."""

_STOPPED = (
    asyncio.CancelledError,
    concurrent.futures.CancelledError,
    ThreadCancelledError,
    GeneratorExit,
)


def _end_of(error: type[BaseException] | None) -> messages.InformEnd:
    """How a block that was left with ``error`` ended."""
    if error is None:
        return messages.InformEnd.DONE
    if issubclass(error, _STOPPED):
        return messages.InformEnd.STOPPED
    return messages.InformEnd.FAILED


async def ashrink_changes(
    definition: SerializableDefinition,
    changes: dict[str, Any],
    structure_registry: StructureRegistry | None,
) -> dict[str, Any]:
    """Some of ``definition``'s args as they travel, each checked as in a whole call.

    Raises:
        TypeError: On one it does not have.
        ShrinkingError: On a value that does not fit its port.
    """
    ports = {port.key: port for port in definition.args or ()}
    unknown = sorted(changes.keys() - ports.keys())
    if unknown:
        raise TypeError(
            f"The inform has no {', '.join(repr(key) for key in unknown)} "
            f"(it has: {', '.join(ports) or 'no args'})"
        )
    return {
        key: await ashrink_arg(ports[key], value, structure_registry=structure_registry)
        for key, value in changes.items()
    }


class TaskLive(Live):
    """A blok one task shows live. Made by the task or an interactions proxy, entered once.

    Args:
        helper: The task it is shown for.
        blok: Makes the blok it opens with, as it is entered.
        shrink: Args as they travel.
        message: What it is listed as.
    """

    def __init__(
        self,
        helper: AssignmentHelper,
        blok: Callable[[], Awaitable[TaskBlok]],
        shrink: Callable[[dict[str, Any]], Awaitable[dict[str, Any]]],
        message: str | None,
    ) -> None:
        self._helper = helper
        self._blok = blok
        self._shrink = shrink
        self._message = message
        self._name: str | None = None
        self._redraws = False
        self._ended = False
        self._args: dict[str, Any] = {}
        self._source: str | None = None
        self._sending = asyncio.Lock()
        self._sent_at = 0.0
        self._flusher: asyncio.Task[None] | None = None

    async def __aenter__(self) -> "TaskLive":
        """Show the blok."""
        if self._name is not None:
            raise RuntimeError("A live blok is entered once: call the inform again")
        blok = await self._blok()
        self._name = self._helper.inform_name(blok.key or "live")
        self._redraws = blok.source is not None
        await self._helper.ainform(blok, self._message, self._name)
        self._sent_at = asyncio.get_running_loop().time()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        """Send what is left to send, and how it ended."""
        self._ended = True
        async with self._sending:
            # Whoever holds the lock sends: the flusher, if any, is only waiting.
            if self._flusher is not None:
                self._flusher.cancel()
            await self._asend(_end_of(exc_type))

    async def aupdate(self, **args: Any) -> None:
        """Change the args named; the others stay as they are."""
        self._check_open()
        shrunk = await self._shrink(args)
        self._check_open()
        self._args.update(shrunk)
        self._flush_soon()

    async def aredraw(self, source: str, **args: Any) -> None:
        """Replace the whole tree by the BSX ``source``, and change the args named with it."""
        self._check_open()
        if not self._redraws:
            raise TypeError(
                "Only a blok shown from its source (task.dynamic_live) is redrawn: a declared "
                "inform keeps the tree it was declared with"
            )
        shrunk = await self._shrink(args)
        self._check_open()
        self._source = source
        self._args.update(shrunk)
        self._flush_soon()

    def _check_open(self) -> None:
        if self._name is None:
            raise RuntimeError("A live blok is changed inside its `with` block")
        if self._ended:
            raise RuntimeError("The live blok has ended: its `with` block was left")

    def _flush_soon(self) -> None:
        if self._flusher is None or self._flusher.done():
            self._flusher = asyncio.create_task(self._aflush())

    async def _aflush(self) -> None:
        """Send what changed, as often as allowed, until nothing is left."""
        loop = asyncio.get_running_loop()
        while self._args or self._source is not None:
            await asyncio.sleep(max(0.0, self._sent_at + INTERVAL - loop.time()))
            await self._helper.aconnected()
            async with self._sending:
                await self._asend(None)
            self._sent_at = loop.time()

    async def _asend(self, ended: messages.InformEnd | None) -> None:
        """Send what changed. The task goes on whatever comes of it."""
        assert self._name is not None
        args, self._args = self._args, {}
        source, self._source = self._source, None
        try:
            await self._helper.aupdate_inform(self._name, args, source, ended)
        except TaskClosedError:
            # The task ended, and its bloks with it.
            logger.debug("Live blok %s outlived its task", self._name)
        except Exception:
            logger.warning("Could not update live blok %s", self._name, exc_info=True)

    def update(self, **args: Any) -> None:
        """Change the args named; the others stay as they are."""
        unkoil(self.aupdate, **args)

    def redraw(self, source: str, **args: Any) -> None:
        """Replace the whole tree by the BSX ``source``, and change the args named with it."""
        unkoil(self.aredraw, source, **args)

    def __enter__(self) -> "TaskLive":
        """Show the blok."""
        return unkoil(self.__aenter__)

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        """Send what is left to send, and how it ended; a cancelled task still does."""
        with shielded():
            unkoil(self.__aexit__, exc_type, exc_val, exc_tb)
