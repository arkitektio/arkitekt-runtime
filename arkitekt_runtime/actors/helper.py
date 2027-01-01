"""The AssignmentHelper is a helper class that is used to manage the assignment"""

from enum import Enum
from typing import Any, Protocol, runtime_checkable

from arkitekt_spec.actions import Execution
from arkitekt_spec.declare.errors import NonDeterministicWorkflow
from arkitekt_spec.declare.task import (
    AssignmentHook,
    AssignPrompt,
    Decision,
    LogLevel,
    TaskBlok,
)
from koil import unkoil
from pydantic import BaseModel, ConfigDict, PrivateAttr

from arkitekt_runtime import messages
from arkitekt_runtime.actors.types import Actor


@runtime_checkable
class _Serializes(Protocol):
    """An actor that carries a structure registry, i.e. one with ports."""

    @property
    def structure_registry(self) -> Any:  # noqa: ANN401 - StructureRegistry
        """What this actor's calls (de)serialize with."""
        ...


class AssignmentHelper(BaseModel):
    """Helper class to manage an assignment during its lifetime.

    Can be used to send logs, progress and to inspect for breakpoints.
    """

    assignment: messages.Assign
    actor: Actor
    model_config = ConfigDict(arbitrary_types_allowed=True)
    _effect_occurrences: dict[Any, int] = PrivateAttr(default_factory=dict)
    _inform_occurrences: dict[str, int] = PrivateAttr(default_factory=dict)

    @property
    def agent(self) -> Any:  # noqa: ANN401 - ActorContext
        """The agent running the actor this assignment belongs to."""
        return self.actor.agent

    @property
    def structure_registry(self) -> Any:  # noqa: ANN401 - StructureRegistry
        """What a call made as this assignment's child (de)serializes with.

        Read off the concrete actor rather than declared on the ``Actor`` protocol: only
        a ``SerializingActor`` carries a registry -- an actor with no ports never shrinks
        anything -- and a mutable protocol attribute would be invariant besides.
        """
        actor = self.actor
        if not isinstance(actor, _Serializes):
            raise ValueError(
                f"The actor running {self.assignment.task!r} does not serialize, so it "
                "has no structure registry for a call to (de)serialize with."
            )
        return actor.structure_registry

    async def alog(
        self, level: LogLevel | messages.LogLevelLiteral, message: str
    ) -> None:
        """Send a log message to the actor.

        Args:
            level (LogLevel): The log level.
            message (str): The log message.
        """
        await self.actor.asend(
            message=messages.Log(
                task=self.assignment.task,
                level=level.value if isinstance(level, Enum) else level,
                message=message,
            )
        )

    def install_hook(self, hook: "AssignmentHook") -> None:
        """Install an assignment hook for the current task.

        Args:
            hook (AssignmentHook): The hook to install.
        """
        self.actor.install_assignment_hook(self.assignment.task, hook)

    async def aprogress(self, progress: int, message: str | None = None) -> None:
        """Send a progress message to the actor.

        Args:
            progress (int): The progress percentage.
            message (Optional[str]): The progress message.
        """
        if progress < 0 or progress > 100:
            raise ValueError("Progress must be between 0 and 100")

        await self.actor.asend(
            message=messages.Progress(
                task=self.assignment.task,
                progress=progress,
                message=message,
            )
        )

    async def aeffect(
        self,
        effect: messages.EffectKind,
        value: Any,  # noqa: ANN401 -- any JSON
        key: str | None = None,
    ) -> None:
        """Record a value the task took from outside itself (an ``EFFECT``).

        Args:
            effect (EffectKind): What was taken (the clock, randomness, a deadline).
            value (Any): The value taken, as JSON.
            key (str | None): What the task calls it; by default the kind and its
                occurrence in this task (``NOW:1``, ``NOW:2``), which a replay matches on.
        """
        await self.actor.asend(
            message=messages.Effect(
                task=self.assignment.task,
                effect=effect,
                value=value,
                key=self._key_for(effect, key),
            )
        )

    def _key_for(self, effect: messages.EffectKind, key: str | None) -> str:
        """The given key, or the effect's kind and its occurrence in this task (``NOW:2``).

        Counted the same whether a value is replayed or taken, so a resumed run of
        deterministic code asks for the same keys in the same order.
        """
        if key is not None:
            return key
        occurrence = self._effect_occurrences.get(effect, 0) + 1
        self._effect_occurrences[effect] = occurrence
        return f"{getattr(effect, 'value', effect)}:{occurrence}"

    @property
    def _recorded(self) -> dict[str, messages.RecordedEffect]:
        resume = self.assignment.resume
        return (
            {entry.key: entry for entry in resume.effects} if resume is not None else {}
        )

    async def areplay(
        self, effect: messages.EffectKind, key: str | None = None
    ) -> tuple[bool, Any, str]:
        """What a resumed workflow recorded under this key: ``(found, value, key)``.

        Pass the returned key to :meth:`aeffect` when nothing was found, so the value
        taken now is recorded under it.

        Raises:
            NonDeterministicWorkflow: The earlier run recorded a different kind of value
                under this key: the code took another path.
        """
        key = self._key_for(effect, key)
        entry = self._recorded.get(key)
        if entry is None:
            return False, None, key
        if entry.effect != effect:
            raise NonDeterministicWorkflow(
                f"Task {self.assignment.task}: the resumed run asked for {getattr(effect, 'value', effect)} "
                f"under {key!r}, where the run it resumes recorded {getattr(entry.effect, 'value', entry.effect)}."
            )
        return True, entry.value, key

    async def ahold(
        self,
        message: str,
        details: dict[str, Any] | None = None,
        prompt: "AssignPrompt | None" = None,
        blok: "TaskBlok | None" = None,
    ) -> "Decision":
        """Hold the task until a person decides (or auto-mode does), or answers through
        ``blok``, and return the decision."""
        return await self.actor.ahold(
            self.assignment.task, message, details, prompt, blok
        )

    async def ainform(
        self, blok: "TaskBlok", message: str | None = None, name: str | None = None
    ) -> None:
        """Show a person ``blok`` while the task goes on; live, under ``name``."""
        await self.actor.ainform(self.assignment.task, blok, message, name)

    def inform_name(self, key: str) -> str:
        """What the next live inform of ``key`` is called in this task (``ui.scan:1``): a
        resumed run that shows the same ones in the same order goes on with them."""
        occurrence = self._inform_occurrences.get(key, 0) + 1
        self._inform_occurrences[key] = occurrence
        return f"{key}:{occurrence}"

    async def aupdate_inform(
        self,
        name: str,
        args: dict[str, Any],
        source: str | None,
        ended: messages.InformEnd | None,
    ) -> None:
        """Change the live inform ``name``, or end it."""
        await self.agent.aupdate_inform(
            messages.InformUpdate(
                task=self.assignment.task,
                inform=name,
                args=args,
                source=source,
                ended=ended,
            )
        )

    async def aconnected(self) -> None:
        """Wait until the backend is there."""
        await self.agent.aconnected()

    @property
    def execution(self) -> Execution:
        """How this task's implementation runs; only a workflow may call other actions."""
        return getattr(self.actor, "execution", Execution.PLAIN)

    @property
    def dynamic_asks(self) -> bool:
        """Whether this task's implementation may ask through a blok made at ask time."""
        return bool(getattr(self.actor, "dynamic_asks", False))

    @property
    def dynamic_calls(self) -> bool:
        """Whether this task's implementation may call actions it found at run time."""
        return bool(getattr(self.actor, "dynamic_calls", False))

    @property
    def dynamic_informs(self) -> bool:
        """Whether this task's implementation may show a blok made at inform time."""
        return bool(getattr(self.actor, "dynamic_informs", False))

    async def abreakpoint(self) -> bool:
        """Check if the actor needs to break"""
        return await self.actor.abreak(self.assignment.task)
        # await self.actor.acheck_needs_break()

    def breakpoint(self) -> bool:
        """Check if the actor needs to break

        This is a blocking call, and should be
        only called from a seperath thread (i.e
        from the actor thread
        )

        """
        return unkoil(self.abreakpoint)

    def progress(self, progress: int, message: str | None = None) -> None:
        """Send a progress message to the agent.

        Args:
            progress (int): The progress percentage.
            message (Optional[str]): The progress message.
        """

        return unkoil(self.aprogress, progress, message=message)

    def log(self, level: LogLevel, message: str) -> None:
        """Send a log message to the agent.

        Args:
            level (LogLevel): The log level.
            message (str): The log message.
        """
        return unkoil(self.alog, level, message)

    @property
    def user(self) -> str:
        """Returns the user that caused the task"""
        return self.assignment.user

    @property
    def task(self) -> str:
        """Returns the governing task that cause the chained that lead to this execution"""
        return self.assignment.task

    @property
    def assigner(self) -> str:
        """Returns the human at the root of the task tree, who assigned it"""
        return self.assignment.assigner or self.assignment.user

    @property
    def org(self) -> str:
        """Returns the organization the task runs in (`<iss>#<org>`)"""
        return self.assignment.org

    @property
    def action(self) -> str:
        """Returns the node that caused the task"""
        return self.assignment.action

    @property
    def args(self) -> dict[str, Any]:
        """Returns the args that caused the task"""
        return self.assignment.args

    @property
    def token(self) -> str | None:
        """Returns the opaque provenance token of the task, if any.

        The token is forwarded untouched to downstream services; it is None
        when the implementation opted out of provenance (needs_token=False).
        """
        return self.assignment.token

    @property
    def traceparent(self) -> str | None:
        """Where in a trace the task was assigned (W3C Trace Context), if anywhere."""
        return self.assignment.traceparent
