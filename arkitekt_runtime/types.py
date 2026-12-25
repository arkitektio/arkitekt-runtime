"""The runtime's own slice of the task protocol: task event kinds, and the requests
that assign, cancel, pause and resume a task (hooks are the spec's).

Seeded from rekuest's generated protocol inputs and owned here from then on (rekuest's
generated modules import these names from this module): every runtime -- the socket
agent and the HTTP server alike -- speaks them.
"""

from enum import Enum
from typing import Annotated, Any

from arkitekt_spec.actions import DescriptorOperator
from arkitekt_spec.declare.task import HookInput
from arkitekt_spec.scalars import ID, ActionHash, Args
from pydantic import (
    AliasChoices,
    BaseModel,
    ConfigDict,
    Field,
    SerializerFunctionWrapHandler,
    model_serializer,
)


class GraphQLDefault:
    """Records a GraphQL field schema default value. The client omits the field so the server applies its own default; this preserves the value for introspection."""

    def __init__(self, value: object) -> None:
        self.value = value

    def __repr__(self) -> str:
        return "GraphQLDefault(" + repr(self.value) + ")"


class TaskEventKind(str, Enum):
    """The event kind of the taskevent"""

    BOUND = "BOUND"
    QUEUED = "QUEUED"
    STARTED = "STARTED"
    PROGRESS = "PROGRESS"
    DELEGATE = "DELEGATE"
    UNASSIGN = "UNASSIGN"
    YIELD = "YIELD"
    COMPLETED = "COMPLETED"
    LOG = "LOG"
    EFFECT = "EFFECT"
    CANCELLING = "CANCELLING"
    CANCELLED = "CANCELLED"
    INTERRUPTING = "INTERRUPTING"
    INTERRUPTED = "INTERRUPTED"
    PAUSING = "PAUSING"
    PAUSED = "PAUSED"
    HELD = "HELD"
    DECIDED = "DECIDED"
    DENIED = "DENIED"
    RESUMING = "RESUMING"
    RESUMED = "RESUMED"
    FAILED = "FAILED"
    CRITICAL = "CRITICAL"
    LOST = "LOST"
    LATE_REPORT = "LATE_REPORT"
    __str__ = str.__str__


class TaskPolicy(str, Enum):
    """Whether the work an agent asks for waits for a person. ASK: a child an agent assigns is held until a person approves it, and the task's own holds wait for a decision. AUTO (auto-mode): children run at once and holds are approved without asking. A root's is chosen on its assign; children inherit it."""

    ASK = "ASK"
    AUTO = "AUTO"
    __str__ = str.__str__


class HoldRemember(str, Enum):
    """What an approval is remembered as: the allowance it leaves on the user's auto list. RUN: this action, whoever asks, for the rest of this run. ASKER: this action whenever the action that asked now asks again, in every run of the user. ALWAYS: this action, whoever asks, in every run of the user."""

    RUN = "RUN"
    ASKER = "ASKER"
    ALWAYS = "ALWAYS"
    __str__ = str.__str__


class SlotNameInput(BaseModel):
    """A slot of the bound agent, under the name the implementation uses for it."""

    name: str = Field(
        description="The slot as the implementation names it: 'left', or a family's 'rack'."
    )
    slot: str = Field(
        description="The agent's own slot it means: 'tray_a', or a family's 'positions'."
    )
    model_config = ConfigDict(
        frozen=True, extra="forbid", populate_by_name=True, use_enum_values=True
    )


class ActionNameInput(BaseModel):
    """An action of the bound agent, for a method the implementation calls otherwise."""

    name: str = Field(description="The method the implementation calls: 'carry'.")
    action: str = Field(description="The agent's action it means, by key: 'transport'.")
    model_config = ConfigDict(
        frozen=True, extra="forbid", populate_by_name=True, use_enum_values=True
    )


class StateNameInput(BaseModel):
    """A state of the bound agent, for a state the implementation reads otherwise."""

    name: str = Field(description="The state the implementation reads: 'position'.")
    state: str = Field(description="The agent's state it means, by key or interface.")
    model_config = ConfigDict(
        frozen=True, extra="forbid", populate_by_name=True, use_enum_values=True
    )


class LockNameInput(BaseModel):
    """A lock of the bound agent, for a lock the implementation asks for otherwise."""

    name: str = Field(description="The lock the implementation asks for: 'motion'.")
    lock: str = Field(description="The agent's lock it means, by key: 'axes'.")
    model_config = ConfigDict(
        frozen=True, extra="forbid", populate_by_name=True, use_enum_values=True
    )


class ArgNameInput(BaseModel):
    """An argument of the bound agent's action, for one the implementation passes otherwise."""

    method: str = Field(description="The method the implementation calls: 'acquire'.")
    name: str = Field(
        description="The argument as the implementation passes it: 'exposure'."
    )
    arg: str = Field(
        description="The argument of the agent's action it means, by key: 'exposure_ms'."
    )
    model_config = ConfigDict(
        frozen=True, extra="forbid", populate_by_name=True, use_enum_values=True
    )


class MappedAgentInput(BaseModel):
    """The input for mapping actions to implementations in a agent."""

    key: str = Field(
        description="The key of the agent to map. This is used to identify the agent in the system."
    )
    agent: ID = Field(
        description="The agent ID to map the actions to. This is used to identify the agent in the system."
    )
    slots: tuple[SlotNameInput, ...] | None = Field(
        default=None,
        description="Slots of this agent under other names than the implementation's. A name left out means the agent's slot of that name.",
    )
    actions: tuple[ActionNameInput, ...] | None = Field(
        default=None,
        description="Its actions for methods the implementation names otherwise. A method left out means the action it demands.",
    )
    states: tuple[StateNameInput, ...] | None = Field(
        default=None,
        description="Its states for names the implementation reads otherwise. A name left out means the state it demands.",
    )
    locks: tuple[LockNameInput, ...] | None = Field(
        default=None,
        description="Its locks for names the implementation asks for otherwise. A name left out means the lock of that key.",
    )
    args: tuple[ArgNameInput, ...] | None = Field(
        default=None,
        description="The arguments of its actions, where they are called otherwise than the implementation passes them. A name left out means the argument of that key.",
    )
    model_config = ConfigDict(
        frozen=True, extra="forbid", populate_by_name=True, use_enum_values=True
    )


class ResolvedDependencyInput(BaseModel):
    """The input for mapping dependencies to implementations in a agent."""

    key: str = Field(
        description="The key of the dependency to map. This is used to identify the dependency in the system."
    )
    mapped_agents: tuple[MappedAgentInput, ...] = Field(
        validation_alias=AliasChoices("mapped_agents", "mappedAgents"),
        serialization_alias="mappedAgents",
        description="The list of mapped agents to map to implementations in agents. This is used to identify the mapped agents in the system.",
    )
    auto_resolve: Annotated[bool | None, GraphQLDefault("False")] = Field(
        validation_alias=AliasChoices("auto_resolve", "autoResolve"),
        serialization_alias="autoResolve",
        default=None,
        description="Whether this dependency should be automatically resolved by the system. If true, the system will attempt to find a agent that can resolve this dependency and assign it to the action when the action is assigned. This is used to enable automatic resolution of dependencies without requiring the user to specify a specific agent for the dependency.",
    )
    "Whether this dependency should be automatically resolved by the system. If true, the system will attempt to find a agent that can resolve this dependency and assign it to the action when the action is assigned. This is used to enable automatic resolution of dependencies without requiring the user to specify a specific agent for the dependency.\nDefault: False"
    model_config = ConfigDict(
        frozen=True, extra="forbid", populate_by_name=True, use_enum_values=True
    )


class StateRequirementInput(BaseModel):
    """What the agent's state must hold for the task to run: the value at `path` (an RFC 6901 pointer into the state `state`) compared with `value` by `operator`. The agent tests it after taking the task's locks; on a mismatch the task ends FAILED with code STATE_PRECONDITION and nothing of it runs."""

    state: str = Field(description="The state interface on the agent.")
    path: str = Field(
        description="An RFC 6901 pointer into the state's value, e.g. '/busy'."
    )
    operator: DescriptorOperator = Field(
        description="How the value at `path` is compared with `value`."
    )
    value: Any | None = Field(
        default=None, description="What the value is compared with."
    )
    model_config = ConfigDict(
        frozen=True, extra="forbid", populate_by_name=True, use_enum_values=True
    )


class AssignInput(BaseModel):
    """The input for assigning args to a action. A GraphQL assign is a ROOT by definition — children are created only over the agent socket (AssignRequest, where parent is mandatory) and by server-internal paths like init hooks, so parent/dependency/method are deliberately absent here."""

    action: ID | None = Field(default=None, description="The action ID to assign to")
    resolution: ID | None = Field(
        default=None,
        description="The resolution ID to assign to when assining to a implementation with dependencies",
    )
    implementation: ID | None = Field(
        default=None,
        description="The implementation ID to assign to when directly assingint to a implementation",
    )
    agent: ID | None = Field(
        default=None,
        description="The agent ID to assign to when directly assingint to a implementation",
    )
    action_hash: ActionHash | None = Field(
        validation_alias=AliasChoices("action_hash", "actionHash"),
        serialization_alias="actionHash",
        default=None,
        description="The hash of the action. This is used to identify the action in the system.",
    )
    interface: str | None = Field(
        default=None,
        description="The interface of the implementation. Only ussable if you also set agent",
    )
    hooks: tuple["HookInput", ...] | None = Field(
        default=None,
        description="The hooks of the task. This is used to identify the task in the system.",
    )
    args: Args = Field(
        description="The args of the task. Its a dictionary of ports and values"
    )
    reference: str | None = Field(
        default=None,
        description="The reference of the task. This is used to identify the task in the system.",
    )
    capture: bool = Field(description="Whether to capture the task.")
    ephemeral: bool | None = Field(
        default=None,
        description="Whether the task, and what it calls, is dropped a while after it ends (the server's ephemeral retention) and never offered for replay. For previews. If it returned a stored structure its row stays, without its history.",
    )
    dependencies: tuple["ResolvedDependencyInput", ...] | None = Field(
        default=None,
        description="The dependencies of the task. This maps dependency keys to implementation IDs.",
    )
    step: bool | None = Field(
        default=None,
        description="Whether the task should step. Ie. go to the next breakpoint",
    )
    policy: TaskPolicy | None = Field(
        default=None,
        description="Whether the work the agents ask for under this task waits for a person: ASK (the default) holds every child an agent assigns until someone approves it; AUTO runs them at once. Only a root takes it; children inherit.",
    )
    state_requires: tuple[StateRequirementInput, ...] | None = Field(
        validation_alias=AliasChoices("state_requires", "stateRequires"),
        serialization_alias="stateRequires",
        default=None,
        description="What the agent's state must hold for the task to run. Refused unless the agent says it tests them.",
    )
    on_lost: str | None = Field(
        validation_alias=AliasChoices("on_lost", "onLost"),
        serialization_alias="onLost",
        default=None,
        description="What becomes of the task should its agent be lost while it runs: FAIL, RESUME (a workflow) or RESTART (anything else, from the start). Unset, a workflow resumes and anything else ends lost.",
    )
    max_resumes: int | None = Field(
        validation_alias=AliasChoices("max_resumes", "maxResumes"),
        serialization_alias="maxResumes",
        default=None,
        description="How often the task may be sent again (resumed or restarted) before it ends lost after all. Unset, the server's own limit applies.",
    )
    balance: str | None = Field(
        default=None,
        description="Which agent runs the task when several could: LEAST_BUSY, ROUND_ROBIN or RANDOM. Unset, the least busy.",
    )
    model_config = ConfigDict(
        frozen=True, extra="forbid", populate_by_name=True, use_enum_values=True
    )

    @model_serializer(mode="wrap")
    def _drop_unset_policy(self, handler: SerializerFunctionWrapHandler) -> Any:  # noqa: ANN401
        # A rekuest from before policies spreads this dump into its assign, which takes no
        # `policy`: unset, it is left out (the server's default, ASK, applies either way).
        # Likewise `state_requires`, which a server from before them does not know.
        data = handler(self)
        if isinstance(data, dict):
            for key in (
                "policy",
                "state_requires",
                "stateRequires",
                "on_lost",
                "onLost",
            ):
                if key in data and not data[key]:
                    data.pop(key)
            for key in ("max_resumes", "maxResumes", "balance"):
                if key in data and data[key] is None:
                    data.pop(key)
        return data


class CancelInput(BaseModel):
    """The input for canceling a task."""

    task: ID = Field(description="The task ID to cancel")
    model_config = ConfigDict(
        frozen=True, extra="forbid", populate_by_name=True, use_enum_values=True
    )


class PauseInput(BaseModel):
    """The input for pausing a task."""

    task: ID = Field(description="The task ID to pause")
    model_config = ConfigDict(
        frozen=True, extra="forbid", populate_by_name=True, use_enum_values=True
    )


class ResumeInput(BaseModel):
    """The input for resuming a task."""

    task: ID = Field(description="The task ID to resume")
    step: Annotated[bool | None, GraphQLDefault("False")] = Field(
        default=None,
        description="Resume only until the next breakpoint instead of running on freely.",
    )
    "Resume only until the next breakpoint instead of running on freely.\nDefault: False"
    model_config = ConfigDict(
        frozen=True, extra="forbid", populate_by_name=True, use_enum_values=True
    )


MappedAgentInput.model_rebuild()
ResolvedDependencyInput.model_rebuild()
AssignInput.model_rebuild()
CancelInput.model_rebuild()
PauseInput.model_rebuild()
ResumeInput.model_rebuild()


class DecideInput(BaseModel):
    """The input for deciding a held task."""

    task: ID = Field(
        description="The held task: a child an agent asked for, or a task that holds itself"
    )
    approved: bool = Field(
        description="Approve (the child runs; a task's own hold carries on approved) or deny (the child ends DENIED without running; a task's own hold carries on denied)"
    )
    answer: str | None = Field(
        default=None,
        description="What the person says with the decision. A child gets it as its Assign's message; a task's own hold gets it back.",
    )
    values: Args | None = Field(
        default=None,
        description="The answer through the blok a task asks with (a hold on a blok), by the blok's returns, and checked against them. Only an approved ask takes them.",
    )
    remember: HoldRemember | None = Field(
        default=None,
        description="Keep the approval as an allowance on the user's auto list, so the action is not asked for again: for the rest of this run (RUN), whenever the same action asks (ASKER), or whoever asks (ALWAYS). Only the approval of a child an agent asked for takes it. What else of the run waits for the same answer is released.",
    )
    model_config = ConfigDict(
        frozen=True, extra="forbid", populate_by_name=True, use_enum_values=True
    )
