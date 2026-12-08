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
class SearchMetadata:
    status: str
    query: str | None = None
    result_count: int = 0
    elapsed_ms: int = 0
    source_urls: tuple[str, ...] = ()


@dataclass(frozen=True)
class AgentResponse:
    agent: Agent
    text: str
    search: SearchMetadata | None = None
    evaluation: "ConversationEvaluationOutcome | None" = None


@dataclass(frozen=True)
class EvaluationIssue:
    item: str
    location: str
    reason: str
    problem: str


@dataclass(frozen=True)
class CorrectionInstruction:
    change: str
    preserve: str


@dataclass(frozen=True)
class EvaluationResult:
    status: str
    issues: tuple[EvaluationIssue, ...] = ()
    instructions: tuple[CorrectionInstruction, ...] = ()
    reason: str | None = None


@dataclass(frozen=True)
class ConversationEvaluationOutcome:
    evaluation_enabled: bool
    evaluation_status: str
    initial_answer: str | None = None
    initial_evaluation: EvaluationResult | None = None
    initial_evaluation_raw: str | None = None
    correction_performed: bool = False
    corrected_text: str | None = None
    re_evaluation: EvaluationResult | None = None
    re_evaluation_raw: str | None = None
    final_source: str = "initial"
    llm_call_count: int = 1
    elapsed_ms: int = 0
    failure_reason: str | None = None


@dataclass(frozen=True)
class Conversation:
    conversation_id: str
    title: str | None
    created_at: str
    updated_at: str


@dataclass(frozen=True)
class ConversationTurn:
    turn_id: int
    conversation_id: str
    turn_number: int
    ai_mode_id: str
    prompt_id: str
    purpose_id: str
    stimulus: Stimulus
    status: str
    started_at: str
    completed_at: str | None = None
    failed_stage: str | None = None
    error_info: str | None = None
    response_text: str | None = None
    agent_id: int | None = None
    context_truncated_turns: int = 0


@dataclass(frozen=True)
class ComparisonModeResult:
    ai_mode_id: str
    prompt_id: str
    status: str
    response_text: str | None = None
    agent_id: int | None = None
    failed_stage: str | None = None
    error_info: str | None = None
    completed_at: str | None = None
    search: SearchMetadata | None = None


@dataclass(frozen=True)
class ConversationComparison:
    comparison_id: str
    conversation_id: str
    stimulus: Stimulus
    history_turn_ids: tuple[int, ...]
    status: str
    started_at: str
    completed_at: str | None = None
    context_truncated_turns: int = 0
    results: tuple[ComparisonModeResult, ...] = ()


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
    conversation_id: str | None = None
    turn_id: int | None = None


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
    conversation_id: str | None = None
    turn_id: int | None = None
    context_truncated_turns: int = 0


@dataclass(frozen=True)
class ObserverData:
    event: ExecutionEvent
    stimulus: Stimulus | None = None
    purpose_ids: tuple[str, ...] = ()
    agents: tuple[Agent, ...] = field(default_factory=tuple)
    agent_response: AgentResponse | None = None
    conversation_id: str | None = None
    turn_id: int | None = None
