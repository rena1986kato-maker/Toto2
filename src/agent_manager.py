"""Agent creation and atomic batch registration."""

from datetime import datetime, timezone
from pathlib import Path

from models import Agent
from sqlite_store import SQLiteStore


def _utc_timestamp() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).strftime("%Y-%m-%dT%H:%M:%SZ")


class AgentManager:
    def __init__(self, database_path: Path | str, store: SQLiteStore):
        self.database_path = Path(database_path)
        self.store = store

    def create_agents(self, stimulus_id: int, purpose_ids: list[str] | tuple[str, ...]) -> tuple[Agent, ...]:
        selected_ids = tuple(purpose_ids) or ("P000",)
        rows = self.store.select(
            "SELECT purpose_id, name, description FROM purpose "
            f"WHERE purpose_id IN ({','.join('?' for _ in selected_ids)})",
            selected_ids,
            table_names="purpose",
        )
        found = {row[0] for row in rows}
        missing = [purpose_id for purpose_id in selected_ids if purpose_id not in found]
        if missing:
            raise LookupError(f"Purpose definitions are missing: {', '.join(missing)}")

        created_at = _utc_timestamp()
        pending = tuple(Agent(0, purpose_id, stimulus_id, created_at, "active") for purpose_id in selected_ids)
        return self.store.register_agents(pending)
