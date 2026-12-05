"""SQLite write transactions for Phase 1."""

import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

from models import Agent, Purpose, Stimulus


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
    def __init__(self, database_path: Path | str):
        self.database_path = Path(database_path)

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

    def register_purposes(self, purposes: Iterable[Purpose]) -> None:
        items = tuple(purposes)
        connection = self._connect()
        try:
            self._begin(connection)
            connection.execute(
                "CREATE TABLE IF NOT EXISTS purpose (purpose_id TEXT PRIMARY KEY, name TEXT NOT NULL, description TEXT NOT NULL)"
            )
            connection.execute(
                "CREATE TABLE IF NOT EXISTS stimulus (stimulus_id INTEGER PRIMARY KEY, content TEXT NOT NULL, input_at TEXT NOT NULL)"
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
            connection.executemany(
                "INSERT INTO purpose (purpose_id, name, description) VALUES (?, ?, ?)",
                ((item.purpose_id, item.name, item.description) for item in items),
            )
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def register_stimulus(self, content: str, input_at: str) -> Stimulus:
        connection = self._connect()
        try:
            self._begin(connection)
            cursor = connection.execute(
                "INSERT INTO stimulus (content, input_at) VALUES (?, ?)", (content, input_at)
            )
            stimulus = Stimulus(cursor.lastrowid, content, input_at)
            connection.commit()
            return stimulus
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def register_agents(self, agents: Iterable[Agent]) -> tuple[Agent, ...]:
        items = tuple(agents)
        connection = self._connect()
        try:
            self._begin(connection)
            stored: list[Agent] = []
            for item in items:
                cursor = connection.execute(
                    "INSERT INTO agent (purpose_id, stimulus_id, created_at, state) VALUES (?, ?, ?, ?)",
                    (item.purpose_id, item.stimulus_id, item.created_at, item.state),
                )
                stored.append(Agent(cursor.lastrowid, item.purpose_id, item.stimulus_id, item.created_at, item.state))
            connection.commit()
            return tuple(stored)
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()
