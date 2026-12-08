"""Append conversation evaluation records to protected daily JSON Lines files."""

import json
import logging
import re
import threading
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Mapping


class ConversationEvaluationLogger:
    RETENTION_DAYS = 30
    FILE_NAME_PATTERN = re.compile(
        r"conversation_evaluation_(\d{4}-\d{2}-\d{2})\.jsonl\Z"
    )

    def __init__(
        self,
        directory: Path | str,
        retention_days: int = RETENTION_DAYS,
    ) -> None:
        if retention_days < 1:
            raise ValueError("Evaluation log retention must be at least one day")
        self.directory = Path(directory)
        self.retention_days = retention_days
        self._lock = threading.Lock()
        self._last_cleanup_date: date | None = None
        try:
            self.directory.mkdir(parents=True, exist_ok=True)
            self._cleanup_old_files(datetime.now(timezone.utc).date())
        except OSError as exc:
            logging.getLogger("toto2.conversation_evaluation_logger").error(
                "Could not initialize conversation evaluation log directory: %s",
                exc,
            )

    def append(self, record: Mapping[str, object]) -> None:
        timestamp = datetime.now(timezone.utc)
        event = dict(record)
        event.setdefault(
            "timestamp",
            timestamp.isoformat(timespec="milliseconds").replace("+00:00", "Z"),
        )
        line = json.dumps(
            event,
            ensure_ascii=False,
            separators=(",", ":"),
        )
        with self._lock:
            self.directory.mkdir(parents=True, exist_ok=True)
            self._cleanup_old_files(timestamp.date())
            path = self.directory / (
                f"conversation_evaluation_{timestamp.date().isoformat()}.jsonl"
            )
            with path.open("a", encoding="utf-8", newline="\n") as log_file:
                log_file.write(line + "\n")

    def list_files(self) -> tuple[Path, ...]:
        with self._lock:
            if not self.directory.exists():
                return ()
            today = datetime.now(timezone.utc).date()
            self._cleanup_old_files(today)
            files = []
            for path in self.directory.iterdir():
                if not path.is_file():
                    continue
                match = self.FILE_NAME_PATTERN.fullmatch(path.name)
                if match is None:
                    continue
                try:
                    date.fromisoformat(match.group(1))
                except ValueError:
                    continue
                files.append(path)
            return tuple(sorted(files, key=lambda path: path.name))

    def read_all(self) -> bytes:
        with self._lock:
            if not self.directory.exists():
                raise FileNotFoundError
            today = datetime.now(timezone.utc).date()
            self._cleanup_old_files(today)
            files = []
            for path in self.directory.iterdir():
                if not path.is_file():
                    continue
                match = self.FILE_NAME_PATTERN.fullmatch(path.name)
                if match is None:
                    continue
                try:
                    date.fromisoformat(match.group(1))
                except ValueError:
                    continue
                files.append(path)
            files = sorted(files, key=lambda path: path.name)
            if not files:
                raise FileNotFoundError
            chunks = []
            for path in files:
                chunks.append(path.read_bytes())
            return b"".join(
                chunk if chunk.endswith(b"\n") else chunk + b"\n"
                for chunk in chunks
            )

    def _cleanup_old_files(self, today: date) -> None:
        if self._last_cleanup_date == today:
            return
        cutoff = today - timedelta(days=self.retention_days)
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
                    logging.getLogger(
                        "toto2.conversation_evaluation_logger"
                    ).error(
                        "Could not remove expired conversation evaluation log: %s",
                        exc,
                    )
        self._last_cleanup_date = today
