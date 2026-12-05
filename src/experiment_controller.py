"""Sequential Phase 1 experiment orchestration."""

import queue
import threading
from datetime import datetime, timezone
from pathlib import Path

from agent_manager import AgentManager
from agent_responder import AgentResponder
from models import AgentResponse, ExecutionEvent, ExecutionResult, Purpose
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
        self.selector = PurposeSelector(self.database_path)
        self.agent_manager = AgentManager(self.database_path, self.store)
        self.agent_responder = AgentResponder()
        self.display_queue: queue.Queue = queue.Queue()
        self.observer = Observer(self.database_path, self.display_queue)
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
        )
        self.observer.publish(event, purpose_ids, agent_response)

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
