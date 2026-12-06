"""Prepare display data by reading the experiment database directly."""

import queue
import sqlite3
from pathlib import Path

from models import Agent, AgentResponse, ExecutionEvent, ObserverData, Stimulus


class Observer:
    def __init__(self, database_path: Path | str, output_queue: queue.Queue):
        self.database_path = Path(database_path)
        self.output_queue = output_queue
        self.history: list[ExecutionEvent] = []

    def publish(
        self,
        event: ExecutionEvent,
        purpose_ids: tuple[str, ...] = (),
        agent_response: AgentResponse | None = None,
        conversation_id: str | None = None,
        turn_id: int | None = None,
    ) -> ObserverData:
        self.history.append(event)
        stimulus = None
        agents: tuple[Agent, ...] = ()
        if event.stimulus_db_id is not None and event.status in ("完了", "失敗"):
            connection = sqlite3.connect(self.database_path, timeout=5)
            try:
                connection.execute("PRAGMA foreign_keys = ON")
                row = connection.execute(
                    "SELECT stimulus_id, content, input_at FROM stimulus WHERE stimulus_id = ?",
                    (event.stimulus_db_id,),
                ).fetchone()
                if row:
                    stimulus = Stimulus(*row)
                    agent_rows = connection.execute(
                        "SELECT agent_id, purpose_id, stimulus_id, created_at, state FROM agent "
                        "WHERE stimulus_id = ? ORDER BY agent_id",
                        (event.stimulus_db_id,),
                    ).fetchall()
                    agents = tuple(Agent(*agent_row) for agent_row in agent_rows)
            finally:
                connection.close()
        display_data = ObserverData(
            event, stimulus, purpose_ids, agents, agent_response, conversation_id, turn_id
        )
        self.output_queue.put(display_data)
        return display_data
