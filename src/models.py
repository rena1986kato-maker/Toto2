"""Shared Phase 1 data structures."""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Purpose:
    purpose_id: str
    name: str
    description: str


@dataclass(frozen=True)
class Stimulus:
    stimulus_id: int
    content: str
    input_at: str

    @property
    def display_id(self) -> str:
        return f"S{self.stimulus_id:04d}"


@dataclass(frozen=True)
class Agent:
    agent_id: int
    purpose_id: str
    stimulus_id: int
    created_at: str
    state: str = "active"

    @property
    def display_id(self) -> str:
        return f"A{self.agent_id:04d}"


@dataclass(frozen=True)
class AgentResponse:
    agent: Agent
    text: str


@dataclass(frozen=True)
class ExecutionEvent:
    run_id: str
    status: str
    stage: str
    timestamp: str
    message: str
    stimulus_id: str | None = None
    stimulus_db_id: int | None = None
    error_info: str | None = None


@dataclass(frozen=True)
class ExecutionResult:
    run_id: str
    success: bool
    stimulus: Stimulus | None = None
    purpose_ids: tuple[str, ...] = ()
    agents: tuple[Agent, ...] = ()
    failed_stage: str | None = None
    error_info: str | None = None
    agent_response: AgentResponse | None = None


@dataclass(frozen=True)
class ObserverData:
    event: ExecutionEvent
    stimulus: Stimulus | None = None
    purpose_ids: tuple[str, ...] = ()
    agents: tuple[Agent, ...] = field(default_factory=tuple)
    agent_response: AgentResponse | None = None
