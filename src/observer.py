"""Prepare display data by reading the experiment database directly."""

import queue
from pathlib import Path

from models import Agent, AgentResponse, ExecutionEvent, ObserverData, Stimulus
from sqlite_store import SQLiteStore


class Observer:
    def __init__(
        self,
        database_path: Path | str | SQLiteStore,
        output_queue: queue.Queue,
    ):
        self.store = (
            database_path
            if isinstance(database_path, SQLiteStore)
            else SQLiteStore(database_path)
        )
        self.database_path = self.store.database_path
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
            rows = self.store.select(
                "SELECT stimulus_id, content, input_at FROM stimulus WHERE stimulus_id = ?",
                (event.stimulus_db_id,),
                table_names="stimulus",
            )
            if rows:
                stimulus = Stimulus(*rows[0])
                agent_rows = self.store.select(
                    "SELECT agent_id, purpose_id, stimulus_id, created_at, state FROM agent "
                    "WHERE stimulus_id = ? ORDER BY agent_id",
                    (event.stimulus_db_id,),
                    table_names="agent",
                )
                agents = tuple(Agent(*agent_row) for agent_row in agent_rows)
        display_data = ObserverData(
            event, stimulus, purpose_ids, agents, agent_response, conversation_id, turn_id
        )
        self.output_queue.put(display_data)
        return display_data
