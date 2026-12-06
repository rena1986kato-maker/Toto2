"""Conversation creation and read-only history access."""

import sqlite3
import uuid
from pathlib import Path

from models import Conversation, ConversationTurn, Stimulus
from sqlite_store import SQLiteStore, utc_timestamp


class ConversationManager:
    def __init__(self, database_path: Path | str, store: SQLiteStore):
        self.database_path = Path(database_path)
        self.store = store

    def create_conversation(self, title: str | None = None) -> Conversation:
        timestamp = utc_timestamp()
        conversation = Conversation(str(uuid.uuid4()), title, timestamp, timestamp)
        self.store.create_conversation(conversation)
        return conversation

    def list_conversations(self) -> tuple[Conversation, ...]:
        connection = sqlite3.connect(self.database_path, timeout=5)
        try:
            rows = connection.execute(
                """SELECT conversation_id, title, created_at, updated_at
                FROM conversation ORDER BY updated_at DESC, conversation_id DESC"""
            ).fetchall()
        finally:
            connection.close()
        return tuple(Conversation(*row) for row in rows)

    def get_conversation(self, conversation_id: str) -> Conversation:
        connection = sqlite3.connect(self.database_path, timeout=5)
        try:
            row = connection.execute(
                """SELECT conversation_id, title, created_at, updated_at
                FROM conversation WHERE conversation_id = ?""",
                (conversation_id,),
            ).fetchone()
        finally:
            connection.close()
        if row is None:
            raise LookupError(f"Conversation not found: {conversation_id}")
        return Conversation(*row)

    def get_turns(
        self,
        conversation_id: str,
        limit: int = 10,
        newest_first: bool = True,
    ) -> tuple[ConversationTurn, ...]:
        if limit < 1:
            raise ValueError("Conversation history limit must be positive")
        connection = sqlite3.connect(self.database_path, timeout=5)
        try:
            rows = connection.execute(
                """SELECT
                    turn.turn_id, turn.conversation_id, turn.turn_number,
                    turn.ai_mode_id, turn.prompt_id, turn.purpose_id,
                    stimulus.stimulus_id, stimulus.content, stimulus.input_at,
                    turn.status, turn.started_at, turn.completed_at,
                    turn.failed_stage, turn.error_info,
                    response.content, response.agent_id, turn.context_truncated_turns
                FROM conversation_turn AS turn
                JOIN stimulus ON stimulus.stimulus_id = turn.stimulus_id
                LEFT JOIN conversation_message AS response
                    ON response.turn_id = turn.turn_id
                    AND response.speaker_type = 'agent'
                WHERE turn.conversation_id = ?
                ORDER BY turn.turn_number DESC
                LIMIT ?""",
                (conversation_id, limit),
            ).fetchall()
        finally:
            connection.close()
        turns = tuple(
            ConversationTurn(
                turn_id=row[0],
                conversation_id=row[1],
                turn_number=row[2],
                ai_mode_id=row[3],
                prompt_id=row[4],
                purpose_id=row[5],
                stimulus=Stimulus(row[6], row[7], row[8]),
                status=row[9],
                started_at=row[10],
                completed_at=row[11],
                failed_stage=row[12],
                error_info=row[13],
                response_text=row[14],
                agent_id=row[15],
                context_truncated_turns=row[16],
            )
            for row in rows
        )
        return turns if newest_first else tuple(reversed(turns))

    def get_llm_history(self, conversation_id: str, limit: int = 10) -> tuple[ConversationTurn, ...]:
        if limit < 1:
            raise ValueError("LLM history limit must be positive")
        connection = sqlite3.connect(self.database_path, timeout=5)
        try:
            rows = connection.execute(
                """SELECT
                    turn.turn_id, turn.conversation_id, turn.turn_number,
                    turn.ai_mode_id, turn.prompt_id, turn.purpose_id,
                    stimulus.stimulus_id, stimulus.content, stimulus.input_at,
                    turn.status, turn.started_at, turn.completed_at,
                    turn.failed_stage, turn.error_info,
                    response.content, response.agent_id, turn.context_truncated_turns
                FROM conversation_turn AS turn
                JOIN stimulus ON stimulus.stimulus_id = turn.stimulus_id
                JOIN conversation_message AS response
                    ON response.turn_id = turn.turn_id
                    AND response.speaker_type = 'agent'
                WHERE turn.conversation_id = ? AND turn.status = 'completed'
                ORDER BY turn.turn_number DESC
                LIMIT ?""",
                (conversation_id, limit),
            ).fetchall()
        finally:
            connection.close()
        newest_first = tuple(
            ConversationTurn(
                turn_id=row[0],
                conversation_id=row[1],
                turn_number=row[2],
                ai_mode_id=row[3],
                prompt_id=row[4],
                purpose_id=row[5],
                stimulus=Stimulus(row[6], row[7], row[8]),
                status=row[9],
                started_at=row[10],
                completed_at=row[11],
                failed_stage=row[12],
                error_info=row[13],
                response_text=row[14],
                agent_id=row[15],
                context_truncated_turns=row[16],
            )
            for row in rows
        )
        return tuple(reversed(newest_first))
