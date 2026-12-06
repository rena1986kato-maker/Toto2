"""Append SQLite data snapshots to daily JSON Lines files."""

import json
import logging
import re
import threading
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Iterable


class SQLiteDataLogger:
    RETENTION_DAYS = 30
    FILE_NAME_PATTERN = re.compile(r"sqlite_(\d{4}-\d{2}-\d{2})\.log\Z")

    def __init__(self, directory: Path | str, retention_days: int = RETENTION_DAYS):
        if retention_days < 1:
            raise ValueError("Log retention must be at least one day")
        self.directory = Path(directory)
        self.retention_days = retention_days
        self._lock = threading.Lock()
        self._last_cleanup_date: date | None = None
        try:
            self.directory.mkdir(parents=True, exist_ok=True)
            self._cleanup_old_files(datetime.now(timezone.utc).date())
        except OSError as exc:
            logging.getLogger("toto2.sqlite_data_logger").error(
                "Could not initialize SQLite data-log directory %s: %s",
                self.directory,
                exc,
            )

    def append(
        self,
        operation: str,
        tables: Iterable[str],
        records: Iterable[dict[str, object]],
    ) -> None:
        timestamp = datetime.now(timezone.utc)
        event = {
            "timestamp": timestamp.isoformat(timespec="milliseconds").replace("+00:00", "Z"),
            "operation": operation,
            "tables": list(tables),
            "records": [
                {key: self._json_value(value) for key, value in record.items()}
                for record in records
            ],
        }
        line = json.dumps(event, ensure_ascii=False, separators=(",", ":"))
        with self._lock:
            self.directory.mkdir(parents=True, exist_ok=True)
            self._cleanup_old_files(timestamp.date())
            path = self.directory / f"sqlite_{timestamp.date().isoformat()}.log"
            with path.open("a", encoding="utf-8", newline="\n") as log_file:
                log_file.write(line + "\n")

    def _cleanup_old_files(self, today: date) -> None:
        if self._last_cleanup_date == today:
            return
        cutoff = today - timedelta(days=self.retention_days - 1)
        for path in self.directory.iterdir():
            if not path.is_file():
                continue
            match = self.FILE_NAME_PATTERN.fullmatch(path.name)
            if match is None:
                continue
            try:
                file_date = date.fromisoformat(match.group(1))
            except ValueError:
                continue
            if file_date < cutoff:
                try:
                    path.unlink()
                except OSError as exc:
                    logging.getLogger("toto2.sqlite_data_logger").error(
                        "Could not remove expired SQLite data log %s: %s",
                        path,
                        exc,
                    )
        self._last_cleanup_date = today

    @staticmethod
    def _json_value(value: object) -> object:
        if isinstance(value, bytes):
            return {"$type": "bytes", "hex": value.hex()}
        return value
