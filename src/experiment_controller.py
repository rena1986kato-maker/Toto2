"""Sequential Phase 1 experiment orchestration."""

import queue
import threading
import logging
import time
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

from agent_manager import AgentManager
from agent_responder import AgentResponder
from conversation_evaluation_logger import ConversationEvaluationLogger
from conversation_manager import ConversationManager
from models import (
    AgentResponse,
    ConversationComparison,
    ExecutionEvent,
    ExecutionResult,
    Purpose,
    SearchMetadata,
    Stimulus,
)
from observer import Observer
from purpose_catalog_loader import register_purpose_catalog
from purpose_selector import PurposeSelector
from sqlite_store import SQLiteStore, create_experiment_database_path
from stimulus_manager import StimulusManager


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).strftime("%Y-%m-%dT%H:%M:%SZ")


class ExperimentController:
    def __init__(self, project_root: Path | str | None = None, database_path: Path | str | None = None):
        self.project_root = Path(project_root) if project_root else Path(__file__).resolve().parents[1]
        self.purpose_path = self.project_root / "data" / "purposes.json"
        self.database_path = Path(database_path) if database_path else create_experiment_database_path(self.project_root)
        self.store = SQLiteStore(self.database_path)
        self.stimulus_manager = StimulusManager(self.store)
        self.selector = PurposeSelector(self.store)
        self.agent_manager = AgentManager(self.database_path, self.store)
        self.agent_responder = AgentResponder()
        self.conversation_manager = ConversationManager(self.database_path, self.store)
        self.evaluation_logger = ConversationEvaluationLogger(
            self.project_root / "logs" / "conversation_evaluation"
        )
        self.display_queue: queue.Queue = queue.Queue()
        self.observer = Observer(self.store, self.display_queue)
        self._prepared = False
        self._purposes: dict[str, Purpose] = {}
        self._run_number = 0
        self._run_lock = threading.Lock()

    def prepare_experiment(self) -> None:
        if self._prepared:
            return
        purposes = register_purpose_catalog(self.purpose_path, self.store)
        self._purposes = {purpose.purpose_id: purpose for purpose in purposes}
        self._prepared = True

    def _notify(
        self,
        run_id: str,
        status: str,
        stage: str,
        message: str,
        stimulus_db_id: int | None = None,
        purpose_ids: tuple[str, ...] = (),
        error_info: str | None = None,
        agent_response: AgentResponse | None = None,
        conversation_id: str | None = None,
        turn_id: int | None = None,
    ) -> None:
        display_stimulus_id = f"S{stimulus_db_id:04d}" if stimulus_db_id is not None else None
        event = ExecutionEvent(
            run_id=run_id,
            status=status,
            stage=stage,
            timestamp=_utc_now(),
            message=message,
            stimulus_id=display_stimulus_id,
            stimulus_db_id=stimulus_db_id,
            error_info=error_info,
            conversation_id=conversation_id,
            turn_id=turn_id,
        )
        self.observer.publish(event, purpose_ids, agent_response, conversation_id, turn_id)

    def run_experiment(self, content: str) -> ExecutionResult:
        if not self._prepared:
            raise RuntimeError("Experiment preparation has not succeeded")
        if not self._run_lock.acquire(blocking=False):
            raise RuntimeError("Another stimulus is already being processed")
        self._run_number += 1
        run_id = f"RUN-{self._run_number:04d}"
        stimulus = None
        purpose_ids: tuple[str, ...] = ()
        agents = ()
        agent_response = None
        stage = "受付"
        try:
            self._notify(run_id, "受付", stage, "刺激を受け付けました")
            stage = "Stimulus"
            self._notify(run_id, "処理中", stage, "Stimulusを登録しています")
            stimulus = self.stimulus_manager.register(content)
            stage = "Purpose"
            self._notify(run_id, "処理中", stage, "Purposeを選択しています", stimulus.stimulus_id)
            purpose_ids = self.selector.select(stimulus)
            stage = "Agent"
            self._notify(run_id, "処理中", stage, "Agentを生成しています", stimulus.stimulus_id, purpose_ids)
            agents = self.agent_manager.create_agents(stimulus.stimulus_id, purpose_ids)
            stage = "Agent応答"
            self._notify(run_id, "処理中", stage, "AgentがStimulusに応答しています", stimulus.stimulus_id, purpose_ids)
            agent = agents[0]
            purpose = self._purposes[agent.purpose_id]
            agent_response = self.agent_responder.respond(stimulus, agent, purpose)
            result = ExecutionResult(
                run_id, True, stimulus, purpose_ids, agents, agent_response=agent_response
            )
            self._notify(
                run_id,
                "完了",
                "完了",
                "実験が完了しました",
                stimulus.stimulus_id,
                purpose_ids,
                agent_response=agent_response,
            )
            return result
        except Exception as exc:
            message = f"{type(exc).__name__}: {exc}"
            self._notify(
                run_id,
                "失敗",
                stage,
                f"{stage}の処理に失敗しました",
                stimulus.stimulus_id if stimulus else None,
                purpose_ids,
                message,
                agent_response,
            )
            return ExecutionResult(
                run_id,
                False,
                stimulus,
                purpose_ids,
                agents,
                agent_response=agent_response,
                failed_stage=stage,
                error_info=message,
            )
        finally:
            self._run_lock.release()

    def _evaluation_history_json(
        self,
        history: tuple,
    ) -> list[dict[str, object]]:
        return [
            {
                "stimulus": turn.stimulus.content,
                "response": turn.response_text,
            }
            for turn in history
        ]

    @staticmethod
    def _evaluation_result_json(evaluation) -> dict[str, object] | None:
        if evaluation is None:
            return None
        return {
            "status": evaluation.status,
            "reason": evaluation.reason,
            "issues": [
                {
                    "evaluation_item": issue.item,
                    "location": issue.location,
                    "reason": issue.reason,
                    "problem": issue.problem,
                }
                for issue in evaluation.issues
            ],
            "instructions": [
                {
                    "change": instruction.change,
                    "preserve": instruction.preserve,
                }
                for instruction in evaluation.instructions
            ],
        }

    def _append_evaluation_log(
        self,
        *,
        conversation_id: str,
        turn_id: int,
        prompt_version: str,
        stimulus: Stimulus,
        history: tuple,
        initial_answer: str | None,
        evaluation_enabled: bool,
        evaluation_outcome,
        final_answer: str | None,
        elapsed_ms: int,
        call_count: int,
        failure_reason: str | None,
    ) -> None:
        if evaluation_outcome is None:
            evaluation_status = "not_run" if not evaluation_enabled else "evaluation_unusable"
            initial_evaluation = None
            initial_evaluation_raw = None
            correction_performed = False
            corrected_text = None
            re_evaluation = None
            re_evaluation_raw = None
            final_source = "initial_generation_failed"
        else:
            evaluation_status = evaluation_outcome.evaluation_status
            initial_evaluation = evaluation_outcome.initial_evaluation
            initial_evaluation_raw = evaluation_outcome.initial_evaluation_raw
            correction_performed = evaluation_outcome.correction_performed
            corrected_text = evaluation_outcome.corrected_text
            re_evaluation = evaluation_outcome.re_evaluation
            re_evaluation_raw = evaluation_outcome.re_evaluation_raw
            final_source = evaluation_outcome.final_source
        record = {
            "conversation_id": conversation_id,
            "turn_id": turn_id,
            "prompt_version": prompt_version,
            "model": self.agent_responder.model,
            "ai_mode": "conversation",
            "evaluation_enabled": evaluation_enabled,
            "stimulus": stimulus.content,
            "evaluated_history": self._evaluation_history_json(history),
            "initial_answer": initial_answer,
            "initial_evaluation": {
                "raw": initial_evaluation_raw,
                "parsed": self._evaluation_result_json(initial_evaluation),
            }
            if evaluation_enabled
            else None,
            "correction_performed": correction_performed,
            "corrected_answer": corrected_text,
            "re_evaluation": {
                "raw": re_evaluation_raw,
                "parsed": self._evaluation_result_json(re_evaluation),
            }
            if evaluation_enabled
            else None,
            "final_answer": final_answer,
            "final_source": final_source,
            "evaluation_status": evaluation_status,
            "llm_call_count": call_count,
            "elapsed_ms": elapsed_ms,
            "failure_reason": failure_reason,
        }
        try:
            self.evaluation_logger.append(record)
        except OSError as exc:
            logging.getLogger("toto2.experiment_controller").error(
                "Conversation evaluation log write failed: %s",
                exc,
            )

    def run_conversation_turn(
        self,
        content: str,
        ai_mode_id: str,
        conversation_id: str | None = None,
        evaluation_enabled: bool = False,
    ) -> ExecutionResult:
        if not self._prepared:
            raise RuntimeError("Experiment preparation has not succeeded")
        if ai_mode_id not in AgentResponder.MODES:
            raise ValueError(f"Unknown AI mode: {ai_mode_id}")
        if ai_mode_id == "conversation" and not isinstance(evaluation_enabled, bool):
            raise ValueError("evaluation_enabled must be a boolean")
        if not content.strip():
            raise ValueError("Stimulus must not be empty or whitespace-only")
        if not self._run_lock.acquire(blocking=False):
            raise RuntimeError("Another stimulus is already being processed")

        self._run_number += 1
        run_id = f"RUN-{self._run_number:04d}"
        purpose_ids = (AgentResponder.PURPOSE_ID,)
        stimulus = None
        agents = ()
        agent_response = None
        current_conversation_id = conversation_id
        turn_id = None
        truncated_turns = 0
        selected_history: tuple = ()
        evaluation_started = time.monotonic()
        stage = "Conversation"
        try:
            if current_conversation_id is None:
                conversation = self.conversation_manager.create_conversation()
                current_conversation_id = conversation.conversation_id
            else:
                self.conversation_manager.get_conversation(current_conversation_id)

            stage = "Stimulus"
            turn_id, turn_number, stimulus = self.store.start_conversation_turn(
                current_conversation_id,
                ai_mode_id,
                AgentResponder.MODE_PROMPT_IDS[ai_mode_id],
                AgentResponder.PURPOSE_ID,
                content,
                _utc_now(),
            )
            self._notify(
                run_id,
                "処理中",
                stage,
                f"Stimulusと処理中Turnを保存しました（Turn {turn_number}）",
                stimulus.stimulus_id,
                purpose_ids,
                conversation_id=current_conversation_id,
                turn_id=turn_id,
            )

            stage = "Agent"
            self._notify(
                run_id,
                "処理中",
                stage,
                "固定Purpose P000のAgentを生成しています",
                stimulus.stimulus_id,
                purpose_ids,
                conversation_id=current_conversation_id,
                turn_id=turn_id,
            )
            agents = self.agent_manager.create_agents(stimulus.stimulus_id, purpose_ids)

            stage = "Agent応答"
            history = self.conversation_manager.get_llm_history(
                current_conversation_id,
                AgentResponder.HISTORY_TURN_LIMIT,
            )
            selected_history, truncated_turns = self.agent_responder.select_shared_history(
                stimulus,
                history,
                evaluation_enabled=(
                    ai_mode_id == "conversation" and evaluation_enabled
                ),
            )
            self.store.update_turn_context(turn_id, truncated_turns)
            self._notify(
                run_id,
                "処理中",
                stage,
                (
                    f"古い完了済み履歴{truncated_turns}ターンを今回のLLM入力から除外しました"
                    if truncated_turns
                    else "AgentがStimulusに応答しています"
                ),
                stimulus.stimulus_id,
                purpose_ids,
                conversation_id=current_conversation_id,
                turn_id=turn_id,
            )
            evaluation_started = time.monotonic()
            agent_response, _ = self.agent_responder.respond_for_mode(
                stimulus,
                agents[0],
                self._purposes[AgentResponder.PURPOSE_ID],
                selected_history,
                ai_mode_id,
                truncated_turns,
                evaluation_enabled if ai_mode_id == "conversation" else False,
            )
            self.store.complete_conversation_turn(
                turn_id,
                agents[0],
                agent_response.text,
                _utc_now(),
            )
            if ai_mode_id == "conversation":
                evaluation_outcome = agent_response.evaluation
                elapsed_ms = (
                    evaluation_outcome.elapsed_ms
                    if evaluation_outcome is not None
                    else max(
                        0,
                        round((time.monotonic() - evaluation_started) * 1000),
                    )
                )
                call_count = (
                    evaluation_outcome.llm_call_count
                    if evaluation_outcome is not None
                    else 1
                )
                initial_answer = (
                    evaluation_outcome.initial_answer
                    if evaluation_outcome is not None
                    else agent_response.text
                )
                self._append_evaluation_log(
                    conversation_id=current_conversation_id,
                    turn_id=turn_id,
                    prompt_version=AgentResponder.MODE_PROMPT_IDS["conversation"],
                    stimulus=stimulus,
                    history=selected_history,
                    initial_answer=initial_answer,
                    evaluation_enabled=evaluation_enabled,
                    evaluation_outcome=evaluation_outcome,
                    final_answer=agent_response.text,
                    elapsed_ms=elapsed_ms,
                    call_count=call_count,
                    failure_reason=(
                        evaluation_outcome.failure_reason
                        if evaluation_outcome is not None
                        else None
                    ),
                )
            result = ExecutionResult(
                run_id,
                True,
                stimulus,
                purpose_ids,
                agents,
                agent_response=agent_response,
                conversation_id=current_conversation_id,
                turn_id=turn_id,
                context_truncated_turns=truncated_turns,
            )
            self._notify(
                run_id,
                "完了",
                "完了",
                "会話ターンが完了しました",
                stimulus.stimulus_id,
                purpose_ids,
                agent_response=agent_response,
                conversation_id=current_conversation_id,
                turn_id=turn_id,
            )
            return result
        except Exception as exc:
            message = f"{type(exc).__name__}: {exc}"
            if turn_id is not None:
                try:
                    self.store.fail_conversation_turn(turn_id, stage, message, _utc_now())
                except Exception as persistence_error:
                    message += (
                        f"; failed to persist turn failure: "
                        f"{type(persistence_error).__name__}: {persistence_error}"
                    )
            if ai_mode_id == "conversation" and turn_id is not None:
                elapsed_ms = max(
                    0,
                    round((time.monotonic() - evaluation_started) * 1000),
                )
                self._append_evaluation_log(
                    conversation_id=current_conversation_id,
                    turn_id=turn_id,
                    prompt_version=AgentResponder.MODE_PROMPT_IDS["conversation"],
                    stimulus=stimulus,
                    history=selected_history,
                    initial_answer=None,
                    evaluation_enabled=evaluation_enabled,
                    evaluation_outcome=None,
                    final_answer=None,
                    elapsed_ms=elapsed_ms,
                    call_count=1,
                    failure_reason=message,
                )
            self._notify(
                run_id,
                "失敗",
                stage,
                f"{stage}の処理に失敗しました",
                stimulus.stimulus_id if stimulus else None,
                purpose_ids,
                message,
                agent_response,
                current_conversation_id,
                turn_id,
            )
            return ExecutionResult(
                run_id,
                False,
                stimulus,
                purpose_ids,
                agents,
                failed_stage=stage,
                error_info=message,
                agent_response=agent_response,
                conversation_id=current_conversation_id,
                turn_id=turn_id,
                context_truncated_turns=truncated_turns,
            )
        finally:
            self._run_lock.release()

    def run_mode_comparison(
        self,
        content: str,
        conversation_id: str | None = None,
    ) -> ConversationComparison:
        if not self._prepared:
            raise RuntimeError("Experiment preparation has not succeeded")
        if not content.strip():
            raise ValueError("Stimulus must not be empty or whitespace-only")
        if not self._run_lock.acquire(blocking=False):
            raise RuntimeError("Another stimulus is already being processed")
        try:
            return self._run_mode_comparison_locked(content, conversation_id)
        finally:
            self._run_lock.release()

    def _run_mode_comparison_locked(
        self,
        content: str,
        conversation_id: str | None,
    ) -> ConversationComparison:
        current_conversation_id = conversation_id
        comparison_id = None
        stimulus = None
        agents = ()
        stage = "Conversation"
        try:
            if current_conversation_id is None:
                conversation = self.conversation_manager.create_conversation()
                current_conversation_id = conversation.conversation_id
            else:
                self.conversation_manager.get_conversation(current_conversation_id)

            history = self.conversation_manager.get_llm_history(
                current_conversation_id,
                AgentResponder.HISTORY_TURN_LIMIT,
            )
            stage = "Stimulus"
            comparison_id, stimulus = self.store.start_conversation_comparison(
                current_conversation_id,
                content,
                (turn.turn_id for turn in history),
                AgentResponder.MODE_PROMPT_IDS,
                _utc_now(),
            )

            stage = "Agent"
            agents = self.agent_manager.create_agents(
                stimulus.stimulus_id,
                (AgentResponder.PURPOSE_ID,),
            )

            stage = "Agent応答"
            selected_history, truncated_turns = self.agent_responder.select_shared_history(
                stimulus, history
            )
            self.store.update_comparison_context(
                comparison_id,
                (turn.turn_id for turn in selected_history),
                truncated_turns,
            )
        except Exception as exc:
            if comparison_id is None:
                raise
            error_info = f"{type(exc).__name__}: {exc}"
            agent_id = agents[0].agent_id if agents else None
            for ai_mode_id in AgentResponder.MODES:
                self.store.fail_comparison_result(
                    comparison_id,
                    ai_mode_id,
                    stage,
                    error_info,
                    _utc_now(),
                    agent_id,
                )
            self.store.finish_conversation_comparison(comparison_id, _utc_now())
            return self.conversation_manager.get_comparison(comparison_id)

        search_by_mode: dict[str, SearchMetadata | None] = {}
        for ai_mode_id in AgentResponder.MODES:
            search_metadata: SearchMetadata | None = None
            try:
                response, _ = self.agent_responder.respond_for_mode(
                    stimulus,
                    agents[0],
                    self._purposes[AgentResponder.PURPOSE_ID],
                    selected_history,
                    ai_mode_id,
                    truncated_turns,
                )
            except Exception as exc:
                self.store.fail_comparison_result(
                    comparison_id,
                    ai_mode_id,
                    "Agent応答",
                    f"{type(exc).__name__}: {exc}",
                    _utc_now(),
                    agents[0].agent_id,
                )
            else:
                search_metadata = response.search
                self.store.complete_comparison_result(
                    comparison_id,
                    ai_mode_id,
                    agents[0],
                    response.text,
                    _utc_now(),
                )
            search_by_mode[ai_mode_id] = search_metadata

        self.store.finish_conversation_comparison(comparison_id, _utc_now())
        comparison = self.conversation_manager.get_comparison(comparison_id)
        return replace(
            comparison,
            results=tuple(
                replace(result, search=search_by_mode.get(result.ai_mode_id))
                for result in comparison.results
            ),
        )
