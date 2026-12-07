"""Conversation creation and read-only history access."""

import json
import uuid
from pathlib import Path

from models import (
    ComparisonModeResult,
    Conversation,
    ConversationComparison,
    ConversationTurn,
    Stimulus,
)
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
        rows = self.store.select(
            """SELECT conversation_id, title, created_at, updated_at
            FROM conversation ORDER BY updated_at DESC, conversation_id DESC""",
            table_names="conversation",
        )
        return tuple(Conversation(*row) for row in rows)

    def get_conversation(self, conversation_id: str) -> Conversation:
        rows = self.store.select(
            """SELECT conversation_id, title, created_at, updated_at
            FROM conversation WHERE conversation_id = ?""",
            (conversation_id,),
            table_names="conversation",
        )
        if not rows:
            raise LookupError(f"Conversation not found: {conversation_id}")
        return Conversation(*rows[0])

    def get_turns(
        self,
        conversation_id: str,
        limit: int = 10,
        newest_first: bool = True,
    ) -> tuple[ConversationTurn, ...]:
        if limit < 1:
            raise ValueError("Conversation history limit must be positive")
        rows = self.store.select(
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
            table_names=("conversation_turn", "stimulus", "conversation_message"),
        )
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
        rows = self.store.select(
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
            table_names=("conversation_turn", "stimulus", "conversation_message"),
        )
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

    def get_comparison(self, comparison_id: str) -> ConversationComparison:
        rows = self.store.select(
            """SELECT
                comparison.comparison_id, comparison.conversation_id,
                comparison.history_turn_ids_json, comparison.status,
                comparison.started_at, comparison.completed_at,
                comparison.context_truncated_turns,
                stimulus.stimulus_id, stimulus.content, stimulus.input_at
            FROM conversation_comparison AS comparison
            JOIN stimulus ON stimulus.stimulus_id = comparison.stimulus_id
            WHERE comparison.comparison_id = ?""",
            (comparison_id,),
            table_names=("conversation_comparison", "stimulus"),
        )
        if not rows:
            raise LookupError(f"Conversation comparison not found: {comparison_id}")
        return self._comparison_from_row(rows[0])

    def get_comparisons(
        self,
        conversation_id: str,
        limit: int = 10,
    ) -> tuple[ConversationComparison, ...]:
        if limit < 1:
            raise ValueError("Comparison history limit must be positive")
        rows = self.store.select(
            """SELECT
                comparison.comparison_id, comparison.conversation_id,
                comparison.history_turn_ids_json, comparison.status,
                comparison.started_at, comparison.completed_at,
                comparison.context_truncated_turns,
                stimulus.stimulus_id, stimulus.content, stimulus.input_at
            FROM conversation_comparison AS comparison
            JOIN stimulus ON stimulus.stimulus_id = comparison.stimulus_id
            WHERE comparison.conversation_id = ?
            ORDER BY comparison.started_at DESC, comparison.comparison_id DESC
            LIMIT ?""",
            (conversation_id, limit),
            table_names=("conversation_comparison", "stimulus"),
        )
        return tuple(self._comparison_from_row(row) for row in rows)

    def _comparison_from_row(self, row: tuple) -> ConversationComparison:
        history_ids = json.loads(row[2])
        if not isinstance(history_ids, list) or any(
            not isinstance(turn_id, int) or isinstance(turn_id, bool)
            for turn_id in history_ids
        ):
            raise ValueError(f"Invalid history snapshot for comparison: {row[0]}")
        result_rows = self.store.select(
            """SELECT ai_mode_id, prompt_id, status, response_text, agent_id,
                failed_stage, error_info, completed_at
            FROM conversation_comparison_result
            WHERE comparison_id = ?
            ORDER BY CASE ai_mode_id
                WHEN 'conversation' THEN 1
                WHEN 'deep_thinking' THEN 2
                ELSE 3
            END""",
            (row[0],),
            table_names="conversation_comparison_result",
        )
        results = tuple(ComparisonModeResult(*result_row) for result_row in result_rows)
        return ConversationComparison(
            comparison_id=row[0],
            conversation_id=row[1],
            stimulus=Stimulus(row[7], row[8], row[9]),
            history_turn_ids=tuple(history_ids),
            status=row[3],
            started_at=row[4],
            completed_at=row[5],
            context_truncated_turns=row[6],
            results=results,
        )
