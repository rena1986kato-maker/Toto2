"""Tests for persisted SQLite data confirmation logs."""

import json
import sys
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Iterable

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sqlite_data_logger import SQLiteDataLogger
from sqlite_store import SQLiteStore


class FailingDataLogger(SQLiteDataLogger):
    def __init__(self):
        self.last_attempt: tuple[
            str, tuple[str, ...], tuple[dict[str, object], ...]
        ] | None = None

    def append(
        self,
        operation: str,
        tables: Iterable[str],
        records: Iterable[dict[str, object]],
    ) -> None:
        self.last_attempt = (operation, tuple(tables), tuple(records))
        raise OSError("log directory is unavailable")


class SQLiteDataLoggingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="toto2_sqlite_log_test_")
        self.root = Path(self.temp.name)
        experiments = self.root / "experiments"
        experiments.mkdir()
        self.database_path = experiments / "toto2.sqlite3"
        self.store = SQLiteStore(self.database_path)
        self.store.migrate()
        self.log_directory = self.root / "logs" / "sqlite"

    def tearDown(self):
        self.temp.cleanup()

    def read_events(self):
        files = sorted(self.log_directory.glob("sqlite_*.log"))
        return [
            json.loads(line)
            for path in files
            for line in path.read_text(encoding="utf-8").splitlines()
        ]

    def test_select_insert_update_and_delete_log_actual_rows(self):
        stimulus = self.store.register_stimulus("入力本文", "2026-12-06T00:00:00Z")
        selected = self.store.select(
            "SELECT stimulus_id, content, input_at FROM stimulus WHERE stimulus_id = ?",
            (stimulus.stimulus_id,),
            table_names="stimulus",
        )
        self.assertEqual(selected[0][1], "入力本文")

        updated = self.store.execute_write(
            "UPDATE stimulus SET content = ? WHERE stimulus_id = ?",
            ("更新後本文", stimulus.stimulus_id),
            table_names="stimulus",
        )
        self.assertEqual(updated[0][1], "更新後本文")

        deleted = self.store.execute_write(
            "DELETE FROM stimulus WHERE stimulus_id = ?",
            (stimulus.stimulus_id,),
            table_names="stimulus",
        )
        self.assertEqual(deleted[0][1], "更新後本文")

        events = self.read_events()
        insert = next(event for event in events if event["operation"] == "INSERT")
        select = next(event for event in events if event["operation"] == "SELECT")
        update = next(event for event in events if event["operation"] == "UPDATE")
        delete = next(event for event in events if event["operation"] == "DELETE")
        self.assertEqual(insert["records"][0]["content"], "入力本文")
        self.assertEqual(select["records"][0]["content"], "入力本文")
        self.assertEqual(update["records"][0]["content"], "更新後本文")
        self.assertEqual(delete["records"][0]["content"], "更新後本文")
        self.assertEqual(events[0]["tables"], ["stimulus"])
        self.assertNotIn("sql", events[0])

    def test_empty_select_is_logged_as_empty_records(self):
        self.store.select(
            "SELECT stimulus_id, content FROM stimulus WHERE stimulus_id = ?",
            (-1,),
            table_names="stimulus",
        )
        events = self.read_events()
        self.assertEqual(events[-1]["operation"], "SELECT")
        self.assertEqual(events[-1]["records"], [])

    def test_log_write_failure_does_not_cancel_database_operation(self):
        data_logger = FailingDataLogger()
        store = SQLiteStore(self.database_path, data_logger=data_logger)
        with self.assertLogs("toto2.sqlite_store", level="ERROR") as captured:
            stimulus = store.register_stimulus("保存される入力", "2026-12-06T00:00:00Z")
            rows = store.select(
                "SELECT stimulus_id, content FROM stimulus WHERE stimulus_id = ?",
                (stimulus.stimulus_id,),
                table_names="stimulus",
            )
        self.assertTrue(
            all("SQLite data log write failed" in message for message in captured.output)
        )
        self.assertIsNotNone(data_logger.last_attempt)
        if data_logger.last_attempt is None:
            self.fail("Expected the SELECT log attempt to be recorded")
        self.assertEqual(data_logger.last_attempt[0], "SELECT")
        self.assertEqual(rows[0][1], "保存される入力")

    def test_retention_removes_only_logs_older_than_30_utc_dates(self):
        today = datetime.now(timezone.utc).date()
        self.log_directory.mkdir(parents=True, exist_ok=True)
        expired = self.log_directory / f"sqlite_{today - timedelta(days=30)}.log"
        boundary = self.log_directory / f"sqlite_{today - timedelta(days=29)}.log"
        current = self.log_directory / f"sqlite_{today}.log"
        unrelated = self.log_directory / "notes.log"
        for path in (expired, boundary, current, unrelated):
            path.write_text("test", encoding="utf-8")

        SQLiteDataLogger(self.log_directory)

        self.assertFalse(expired.exists())
        self.assertTrue(boundary.exists())
        self.assertTrue(current.exists())
        self.assertTrue(unrelated.exists())


if __name__ == "__main__":
    unittest.main()
