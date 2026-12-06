"""SQLite write transactions for Phase 1."""

import logging
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

from models import Agent, Conversation, Purpose, Stimulus
from sqlite_data_logger import SQLiteDataLogger


def utc_timestamp() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).strftime("%Y-%m-%dT%H:%M:%SZ")


def create_experiment_database_path(project_root: Path | None = None) -> Path:
    root = project_root or Path(__file__).resolve().parents[1]
    directory = root / "experiments"
    directory.mkdir(parents=True, exist_ok=True)
    while True:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        candidate = directory / f"experiment_{stamp}_{uuid.uuid4().hex}.sqlite3"
        try:
            with candidate.open("xb"):
                return candidate
        except FileExistsError:
            continue


class SQLiteStore:
    SCHEMA_VERSION = 1

    def __init__(
        self,
        database_path: Path | str,
        data_logger: SQLiteDataLogger | None = None,
    ):
        self.database_path = Path(database_path)
        project_root = (
            self.database_path.parent.parent
            if self.database_path.parent.name.lower() == "experiments"
            else self.database_path.parent
        )
        self.data_logger = data_logger or SQLiteDataLogger(project_root / "logs" / "sqlite")

    @staticmethod
    def _normalize_table_names(table_names: str | Iterable[str]) -> tuple[str, ...]:
        tables = (table_names,) if isinstance(table_names, str) else tuple(table_names)
        if not tables or any(not table for table in tables):
            raise ValueError("At least one SQLite table name is required for data logging")
        return tables

    @staticmethod
    def _records_from_cursor(cursor: sqlite3.Cursor, rows: Iterable[tuple]) -> list[dict[str, object]]:
        if cursor.description is None:
            return []
        names = []
        occurrences: dict[str, int] = {}
        for column in cursor.description:
            name = column[0]
            occurrences[name] = occurrences.get(name, 0) + 1
            names.append(
                name if occurrences[name] == 1 else f"{name}_{occurrences[name]}"
            )
        return [dict(zip(names, row)) for row in rows]

    def _record_event(
        self,
        operation: str,
        tables: tuple[str, ...],
        records: Iterable[dict[str, object]],
    ) -> None:
        try:
            self.data_logger.append(operation, tables, records)
        except OSError as exc:
            logging.getLogger("toto2.sqlite_store").error(
                "SQLite data log write failed after database %s on %s: %s",
                operation,
                ", ".join(tables),
                exc,
            )

    def _select_records(
        self,
        connection: sqlite3.Connection,
        sql: str,
        parameters: Iterable[object],
        tables: tuple[str, ...],
    ) -> tuple[tuple, ...]:
        cursor = connection.execute(sql, tuple(parameters))
        rows = tuple(cursor.fetchall())
        self._record_event(
            "SELECT",
            tables,
            self._records_from_cursor(cursor, rows),
        )
        return rows

    def select(
        self,
        sql: str,
        parameters: Iterable[object] = (),
        *,
        table_names: str | Iterable[str],
    ) -> tuple[tuple, ...]:
        tables = self._normalize_table_names(table_names)
        connection = self._connect()
        try:
            return self._select_records(connection, sql, parameters, tables)
        finally:
            connection.close()

    def _execute_write(
        self,
        connection: sqlite3.Connection,
        sql: str,
        parameters: Iterable[object],
        operation: str,
        tables: tuple[str, ...],
        pending_events: list[tuple[str, tuple[str, ...], list[dict[str, object]]]],
    ) -> tuple[tuple, ...]:
        statement = sql.strip().rstrip(";")
        if " RETURNING " not in f" {statement.upper()} ":
            statement += " RETURNING *"
        cursor = connection.execute(statement, tuple(parameters))
        rows = tuple(cursor.fetchall())
        pending_events.append(
            (operation, tables, self._records_from_cursor(cursor, rows))
        )
        return rows

    def _flush_write_events(
        self,
        events: Iterable[tuple[str, tuple[str, ...], list[dict[str, object]]]],
    ) -> None:
        for operation, tables, records in events:
            self._record_event(operation, tables, records)

    def execute_write(
        self,
        sql: str,
        parameters: Iterable[object] = (),
        *,
        table_names: str | Iterable[str],
    ) -> tuple[tuple, ...]:
        operation = sql.lstrip().split(None, 1)[0].upper() if sql.strip() else ""
        if operation not in {"INSERT", "UPDATE", "DELETE"}:
            raise ValueError("SQLite data writes must be INSERT, UPDATE, or DELETE")
        tables = self._normalize_table_names(table_names)
        pending_events: list[
            tuple[str, tuple[str, ...], list[dict[str, object]]]
        ] = []
        connection = self._connect()
        try:
            self._begin(connection)
            rows = self._execute_write(
                connection,
                sql,
                parameters,
                operation,
                tables,
                pending_events,
            )
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()
        self._flush_write_events(pending_events)
        return rows

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database_path, timeout=5)
        connection.execute("PRAGMA foreign_keys = ON")
        if connection.execute("PRAGMA foreign_keys").fetchone()[0] != 1:
            connection.close()
            raise RuntimeError("SQLite foreign key enforcement could not be enabled")
        return connection

    @staticmethod
    def _begin(connection: sqlite3.Connection) -> None:
        connection.execute("BEGIN")

    def migrate(self) -> None:
        connection = self._connect()
        try:
            version = connection.execute("PRAGMA user_version").fetchone()[0]
            if version > self.SCHEMA_VERSION:
                raise RuntimeError(
                    f"Database schema version {version} is newer than supported version "
                    f"{self.SCHEMA_VERSION}"
                )
            connection.execute("BEGIN EXCLUSIVE")
            connection.execute(
                "CREATE TABLE IF NOT EXISTS purpose "
                "(purpose_id TEXT PRIMARY KEY, name TEXT NOT NULL, description TEXT NOT NULL)"
            )
            connection.execute(
                "CREATE TABLE IF NOT EXISTS stimulus "
                "(stimulus_id INTEGER PRIMARY KEY, content TEXT NOT NULL, input_at TEXT NOT NULL)"
            )
            connection.execute(
                """CREATE TABLE IF NOT EXISTS agent (
                    agent_id INTEGER PRIMARY KEY,
                    purpose_id TEXT NOT NULL REFERENCES purpose(purpose_id),
                    stimulus_id INTEGER NOT NULL REFERENCES stimulus(stimulus_id),
                    created_at TEXT NOT NULL,
                    state TEXT NOT NULL DEFAULT 'active'
                )"""
            )
            if version < 1:
                connection.execute(
                    """CREATE TABLE conversation (
                        conversation_id TEXT PRIMARY KEY,
                        title TEXT,
                        created_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL
                    )"""
                )
                connection.execute(
                    """CREATE TABLE conversation_turn (
                        turn_id INTEGER PRIMARY KEY,
                        conversation_id TEXT NOT NULL REFERENCES conversation(conversation_id),
                        turn_number INTEGER NOT NULL CHECK (turn_number > 0),
                        ai_mode_id TEXT NOT NULL,
                        prompt_id TEXT NOT NULL,
                        purpose_id TEXT NOT NULL REFERENCES purpose(purpose_id),
                        stimulus_id INTEGER NOT NULL REFERENCES stimulus(stimulus_id),
                        status TEXT NOT NULL CHECK (
                            status IN ('pending', 'processing', 'completed', 'failed')
                        ),
                        started_at TEXT NOT NULL,
                        completed_at TEXT,
                        failed_stage TEXT,
                        error_info TEXT,
                        context_truncated_turns INTEGER NOT NULL DEFAULT 0
                            CHECK (context_truncated_turns >= 0),
                        UNIQUE (conversation_id, turn_number)
                    )"""
                )
                connection.execute(
                    """CREATE TABLE conversation_message (
                        message_id INTEGER PRIMARY KEY,
                        turn_id INTEGER NOT NULL REFERENCES conversation_turn(turn_id),
                        sequence_no INTEGER NOT NULL CHECK (sequence_no > 0),
                        speaker_type TEXT NOT NULL CHECK (speaker_type IN ('user', 'agent')),
                        content TEXT,
                        stimulus_id INTEGER REFERENCES stimulus(stimulus_id),
                        created_at TEXT NOT NULL,
                        agent_id INTEGER REFERENCES agent(agent_id),
                        purpose_id TEXT REFERENCES purpose(purpose_id),
                        CHECK (
                            (speaker_type = 'user' AND content IS NULL
                                AND stimulus_id IS NOT NULL AND agent_id IS NULL)
                            OR
                            (speaker_type = 'agent' AND content IS NOT NULL
                                AND stimulus_id IS NULL AND agent_id IS NOT NULL)
                        ),
                        UNIQUE (turn_id, sequence_no)
                    )"""
                )
                connection.execute(
                    "CREATE INDEX conversation_turn_history "
                    "ON conversation_turn(conversation_id, status, turn_number)"
                )
                connection.execute(
                    "CREATE INDEX conversation_message_turn "
                    "ON conversation_message(turn_id, sequence_no)"
                )
                connection.execute("PRAGMA user_version = 1")
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def register_purposes(self, purposes: Iterable[Purpose]) -> None:
        items = tuple(purposes)
        if not items:
            raise ValueError("Purpose catalog must not be empty")
        self.migrate()
        connection = self._connect()
        pending_events: list[
            tuple[str, tuple[str, ...], list[dict[str, object]]]
        ] = []
        try:
            self._begin(connection)
            for item in items:
                self._execute_write(
                    connection,
                    "INSERT OR IGNORE INTO purpose (purpose_id, name, description) "
                    "VALUES (?, ?, ?)",
                    (item.purpose_id, item.name, item.description),
                    "INSERT",
                    ("purpose",),
                    pending_events,
                )
            rows = self._select_records(
                connection,
                "SELECT purpose_id, name, description FROM purpose WHERE purpose_id IN "
                f"({','.join('?' for _ in items)})",
                tuple(item.purpose_id for item in items),
                ("purpose",),
            )
            existing = {row[0]: (row[1], row[2]) for row in rows}
            mismatches = [
                item.purpose_id
                for item in items
                if existing.get(item.purpose_id) != (item.name, item.description)
            ]
            if mismatches:
                raise ValueError(
                    "Stored Purpose definitions differ from the catalog: " + ", ".join(mismatches)
                )
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()
        self._flush_write_events(pending_events)

    def create_conversation(self, conversation: Conversation) -> None:
        connection = self._connect()
        pending_events: list[
            tuple[str, tuple[str, ...], list[dict[str, object]]]
        ] = []
        try:
            self._begin(connection)
            self._execute_write(
                connection,
                "INSERT INTO conversation (conversation_id, title, created_at, updated_at) "
                "VALUES (?, ?, ?, ?)",
                (
                    conversation.conversation_id,
                    conversation.title,
                    conversation.created_at,
                    conversation.updated_at,
                ),
                "INSERT",
                ("conversation",),
                pending_events,
            )
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()
        self._flush_write_events(pending_events)

    def start_conversation_turn(
        self,
        conversation_id: str,
        ai_mode_id: str,
        prompt_id: str,
        purpose_id: str,
        content: str,
        started_at: str,
    ) -> tuple[int, int, Stimulus]:
        connection = self._connect()
        pending_events: list[
            tuple[str, tuple[str, ...], list[dict[str, object]]]
        ] = []
        try:
            self._begin(connection)
            if not self._select_records(
                connection,
                "SELECT 1 FROM conversation WHERE conversation_id = ?",
                (conversation_id,),
                ("conversation",),
            ):
                raise LookupError(f"Conversation not found: {conversation_id}")
            turn_number = self._select_records(
                connection,
                "SELECT COALESCE(MAX(turn_number), 0) + 1 FROM conversation_turn "
                "WHERE conversation_id = ?",
                (conversation_id,),
                ("conversation_turn",),
            )[0][0]
            stimulus_rows = self._execute_write(
                connection,
                "INSERT INTO stimulus (content, input_at) VALUES (?, ?)",
                (content, started_at),
                "INSERT",
                ("stimulus",),
                pending_events,
            )
            stimulus = Stimulus(stimulus_rows[0][0], content, started_at)
            turn_rows = self._execute_write(
                connection,
                """INSERT INTO conversation_turn (
                    conversation_id, turn_number, ai_mode_id, prompt_id, purpose_id, stimulus_id,
                    status, started_at
                ) VALUES (?, ?, ?, ?, ?, ?, 'processing', ?)""",
                (
                    conversation_id,
                    turn_number,
                    ai_mode_id,
                    prompt_id,
                    purpose_id,
                    stimulus.stimulus_id,
                    started_at,
                ),
                "INSERT",
                ("conversation_turn",),
                pending_events,
            )
            self._execute_write(
                connection,
                """INSERT INTO conversation_message (
                    turn_id, sequence_no, speaker_type, content, stimulus_id, created_at
                ) VALUES (?, 1, 'user', NULL, ?, ?)""",
                (turn_rows[0][0], stimulus.stimulus_id, started_at),
                "INSERT",
                ("conversation_message",),
                pending_events,
            )
            self._execute_write(
                connection,
                "UPDATE conversation SET updated_at = ? WHERE conversation_id = ?",
                (started_at, conversation_id),
                "UPDATE",
                ("conversation",),
                pending_events,
            )
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()
        self._flush_write_events(pending_events)
        return turn_rows[0][0], turn_number, stimulus

    def update_turn_context(self, turn_id: int, truncated_turns: int) -> None:
        connection = self._connect()
        pending_events: list[
            tuple[str, tuple[str, ...], list[dict[str, object]]]
        ] = []
        try:
            self._begin(connection)
            rows = self._execute_write(
                connection,
                "UPDATE conversation_turn SET context_truncated_turns = ? "
                "WHERE turn_id = ? AND status = 'processing'",
                (truncated_turns, turn_id),
                "UPDATE",
                ("conversation_turn",),
                pending_events,
            )
            if len(rows) != 1:
                raise LookupError(f"Processing conversation turn not found: {turn_id}")
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()
        self._flush_write_events(pending_events)

    def complete_conversation_turn(
        self,
        turn_id: int,
        agent: Agent,
        response_text: str,
        completed_at: str,
    ) -> None:
        connection = self._connect()
        pending_events: list[
            tuple[str, tuple[str, ...], list[dict[str, object]]]
        ] = []
        try:
            self._begin(connection)
            rows = self._select_records(
                connection,
                "SELECT purpose_id, status FROM conversation_turn WHERE turn_id = ?",
                (turn_id,),
                ("conversation_turn",),
            )
            if not rows or rows[0][1] != "processing":
                raise LookupError(f"Processing conversation turn not found: {turn_id}")
            if rows[0][0] != agent.purpose_id:
                raise ValueError("Agent Purpose does not match the fixed Purpose on the turn")
            self._execute_write(
                connection,
                """INSERT INTO conversation_message (
                    turn_id, sequence_no, speaker_type, content, created_at, agent_id, purpose_id
                ) VALUES (?, 2, 'agent', ?, ?, ?, ?)""",
                (turn_id, response_text, completed_at, agent.agent_id, agent.purpose_id),
                "INSERT",
                ("conversation_message",),
                pending_events,
            )
            self._execute_write(
                connection,
                "UPDATE conversation_turn SET status = 'completed', completed_at = ? "
                "WHERE turn_id = ?",
                (completed_at, turn_id),
                "UPDATE",
                ("conversation_turn",),
                pending_events,
            )
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()
        self._flush_write_events(pending_events)

    def fail_conversation_turn(
        self,
        turn_id: int,
        failed_stage: str,
        error_info: str,
        failed_at: str,
    ) -> None:
        connection = self._connect()
        pending_events: list[
            tuple[str, tuple[str, ...], list[dict[str, object]]]
        ] = []
        try:
            self._begin(connection)
            rows = self._execute_write(
                connection,
                """UPDATE conversation_turn
                SET status = 'failed', failed_stage = ?, error_info = ?, completed_at = ?
                WHERE turn_id = ? AND status IN ('pending', 'processing')""",
                (failed_stage, error_info, failed_at, turn_id),
                "UPDATE",
                ("conversation_turn",),
                pending_events,
            )
            if len(rows) != 1:
                raise LookupError(f"Open conversation turn not found: {turn_id}")
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()
        self._flush_write_events(pending_events)

    def register_stimulus(self, content: str, input_at: str) -> Stimulus:
        connection = self._connect()
        pending_events: list[
            tuple[str, tuple[str, ...], list[dict[str, object]]]
        ] = []
        try:
            self._begin(connection)
            rows = self._execute_write(
                connection,
                "INSERT INTO stimulus (content, input_at) VALUES (?, ?)",
                (content, input_at),
                "INSERT",
                ("stimulus",),
                pending_events,
            )
            stimulus = Stimulus(rows[0][0], content, input_at)
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()
        self._flush_write_events(pending_events)
        return stimulus

    def register_agents(self, agents: Iterable[Agent]) -> tuple[Agent, ...]:
        items = tuple(agents)
        connection = self._connect()
        pending_events: list[
            tuple[str, tuple[str, ...], list[dict[str, object]]]
        ] = []
        try:
            self._begin(connection)
            stored: list[Agent] = []
            for item in items:
                rows = self._execute_write(
                    connection,
                    "INSERT INTO agent (purpose_id, stimulus_id, created_at, state) "
                    "VALUES (?, ?, ?, ?)",
                    (item.purpose_id, item.stimulus_id, item.created_at, item.state),
                    "INSERT",
                    ("agent",),
                    pending_events,
                )
                stored.append(
                    Agent(rows[0][0], item.purpose_id, item.stimulus_id, item.created_at, item.state)
                )
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()
        self._flush_write_events(pending_events)
        return tuple(stored)
