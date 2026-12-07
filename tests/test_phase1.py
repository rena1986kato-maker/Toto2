"""Phase 1 acceptance tests. All generated data stays in temporary directories."""

import json
import io
import sqlite3
import sys
import threading
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.error import URLError

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agent_manager import AgentManager
from agent_responder import AgentResponder, AgentResponseError
from experiment_controller import ExperimentController
from models import Agent, Purpose, Stimulus
from purpose_catalog_loader import PurposeCatalogError, load_purpose_catalog
from purpose_selector import PurposeSelectionError, PurposeSelector
from sqlite_store import SQLiteStore
from stimulus_manager import StimulusManager
from workbench import Workbench


PURPOSES = [
    {"purpose_id": "P000", "name": "分からないことを整理する", "description": "分からないことを整理する"},
    {"purpose_id": "P001", "name": "探索する", "description": "知らないことを知りたい、調べたい"},
    {"purpose_id": "P002", "name": "休息する", "description": "休みたい、負担を減らしたい"},
    {"purpose_id": "P003", "name": "誰かと過ごす", "description": "他者と関わりたい、交流したい"},
    {"purpose_id": "P004", "name": "現実的に考える", "description": "制約や実現性を確認したい"},
    {"purpose_id": "P005", "name": "行動を決める", "description": "次に何をするか決めたい"},
]


class PhaseOneTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="toto2_test_")
        self.root = Path(self.temp.name)
        (self.root / "data").mkdir()
        self.purpose_file = self.root / "data" / "purposes.json"
        self.purpose_file.write_text(json.dumps(PURPOSES, ensure_ascii=False), encoding="utf-8")
        self.db_path = self.root / "experiment.sqlite3"
        self.store = SQLiteStore(self.db_path)
        self.store.register_purposes(load_purpose_catalog(self.purpose_file))

    def tearDown(self):
        self.temp.cleanup()

    @staticmethod
    def llm_response(purpose_ids):
        response_text = json.dumps({"purpose_ids": purpose_ids})
        return PhaseOneTests.ollama_response(response_text)

    @staticmethod
    def ollama_response(response_text):
        return io.BytesIO(json.dumps({"response": response_text}).encode("utf-8"))

    def test_catalog_validation_and_duplicates(self):
        self.assertEqual(len(load_purpose_catalog(self.purpose_file)), 6)
        duplicate = PURPOSES + [PURPOSES[1]]
        self.purpose_file.write_text(json.dumps(duplicate, ensure_ascii=False), encoding="utf-8")
        with self.assertRaisesRegex(PurposeCatalogError, "Duplicate Purpose ID"):
            load_purpose_catalog(self.purpose_file)

    def test_stimulus_preserved_and_repeat_gets_new_ids(self):
        manager = StimulusManager(self.store)
        first = manager.register(" \nそのまま保存\t ")
        second = manager.register(" \nそのまま保存\t ")
        self.assertEqual(first.content, " \nそのまま保存\t ")
        self.assertNotEqual(first.stimulus_id, second.stimulus_id)

    def test_selector_sends_stimulus_and_database_definitions_and_validates_result(self):
        stimulus = StimulusManager(self.store).register("テスト")

        def fake_urlopen(request, timeout):
            payload = json.loads(request.data.decode("utf-8"))
            self.assertEqual(request.full_url, "http://127.0.0.1:11434/api/generate")
            self.assertEqual(timeout, 120)
            self.assertEqual(payload["model"], "qwen3.5:4b")
            self.assertEqual(payload["format"], "json")
            self.assertFalse(payload["stream"])
            self.assertFalse(payload["think"])
            prompt = payload["prompt"]
            self.assertIn(stimulus.content, prompt)
            self.assertIn("探索する", prompt)
            self.assertIn("知らないことを知りたい、調べたい", prompt)
            self.assertNotIn("P000", prompt)
            self.assertIn("1件だけ", prompt)
            return self.llm_response(["P001"])

        with patch("purpose_selector.urllib.request.urlopen", side_effect=fake_urlopen):
            selected = PurposeSelector(self.db_path).select(stimulus)
        self.assertEqual(selected, ("P001",))

    def test_selector_rejects_invalid_llm_outputs_without_repair(self):
        stimulus = StimulusManager(self.store).register("テスト")
        invalid_responses = (
            ("not-json", "valid JSON"),
            (json.dumps({"other": []}), "purpose_ids"),
            (json.dumps({"purpose_ids": []}), "exactly 1"),
            (json.dumps({"purpose_ids": ["P001", "P002"]}), "exactly 1"),
            (json.dumps({"purpose_ids": ["P006"]}), "outside"),
            (json.dumps({"purpose_ids": ["P001", "P001"]}), "exactly 1"),
            (json.dumps({"purpose_ids": ["P001"], "reason": "extra"}), "only"),
        )
        selector = PurposeSelector(self.db_path)
        for response_text, expected_error in invalid_responses:
            with self.subTest(response=response_text):
                body = io.BytesIO(json.dumps({"response": response_text}).encode("utf-8"))
                with patch("purpose_selector.urllib.request.urlopen", return_value=body) as request:
                    with self.assertRaisesRegex(PurposeSelectionError, expected_error):
                        selector.select(stimulus)
                    request.assert_called_once()

    def test_agent_responder_sends_stimulus_and_purpose_and_returns_text(self):
        stimulus = Stimulus(12, "今日は何をしようか迷っている", "2026-01-01T00:00:00Z")
        agent = Agent(34, "P001", stimulus.stimulus_id, "2026-01-01T00:00:00Z")
        purpose = Purpose("P001", "探索する", "知らないことを知りたい、調べたい")
        expected_text = "まずは、興味のあることを探してみよう。"

        def fake_urlopen(request, timeout):
                    payload = json.loads(request.data.decode("utf-8"))
                    self.assertEqual(request.full_url, "http://127.0.0.1:11434/api/generate")
                    self.assertEqual(timeout, 120)
                    self.assertEqual(payload["model"], "qwen3.5:4b")
                    self.assertFalse(payload["stream"])
                    self.assertFalse(payload["think"])
                    self.assertNotIn("format", payload)
                    self.assertNotIn("options", payload)
                    prompt = payload["prompt"]
                    for value in (stimulus.content, agent.purpose_id, purpose.name, purpose.description):
                        self.assertIn(value, prompt)
                    return self.ollama_response(expected_text)

        with patch("agent_responder.urllib.request.urlopen", side_effect=fake_urlopen):
                    result = AgentResponder().respond(stimulus, agent, purpose)
        self.assertEqual(result.agent, agent)
        self.assertEqual(result.text, expected_text)

    def test_agent_responder_surfaces_ollama_connection_failure(self):
        stimulus = Stimulus(1, "刺激", "2026-01-01T00:00:00Z")
        agent = Agent(1, "P001", 1, "2026-01-01T00:00:00Z")
        purpose = Purpose("P001", "探索する", "調べる")
        with patch(
                    "agent_responder.urllib.request.urlopen", side_effect=URLError("connection refused")
        ) as request:
                    with self.assertRaisesRegex(AgentResponseError, "Could not connect to Ollama"):
                        AgentResponder().respond(stimulus, agent, purpose)
                    request.assert_called_once()

    def test_selector_surfaces_ollama_connection_failure(self):
        stimulus = StimulusManager(self.store).register("テスト")
        with patch(
            "purpose_selector.urllib.request.urlopen", side_effect=URLError("connection refused")
        ) as request:
            with self.assertRaisesRegex(PurposeSelectionError, "Could not connect to Ollama"):
                PurposeSelector(self.db_path).select(stimulus)
            request.assert_called_once()

    def test_selector_rejects_abnormal_ollama_envelope(self):
        stimulus = StimulusManager(self.store).register("テスト")
        with patch(
            "purpose_selector.urllib.request.urlopen",
            return_value=io.BytesIO(b'{"message":"response field is missing"}'),
        ):
            with self.assertRaisesRegex(PurposeSelectionError, "missing its text response"):
                PurposeSelector(self.db_path).select(stimulus)

    def test_selector_connection_and_model_are_configurable(self):
        selector = PurposeSelector(
            self.db_path,
            api_base_url="http://localhost:12345/",
            model="another-local-model",
            timeout_seconds=7,
        )
        self.assertEqual(selector.api_base_url, "http://localhost:12345")
        self.assertEqual(selector.model, "another-local-model")
        self.assertEqual(selector.timeout_seconds, 7)

    def test_agent_batch_is_atomic_on_foreign_key_failure(self):
        stimulus = StimulusManager(self.store).register("テスト")
        manager = AgentManager(self.db_path, self.store)
        good = Agent(0, "P001", stimulus.stimulus_id, "2026-01-01T00:00:00Z")
        bad = Agent(0, "PX99", stimulus.stimulus_id, "2026-01-01T00:00:00Z")
        with self.assertRaises(sqlite3.IntegrityError):
            self.store.register_agents((good, bad))
        connection = sqlite3.connect(self.db_path)
        try:
            self.assertEqual(connection.execute("SELECT COUNT(*) FROM agent").fetchone()[0], 0)
            self.assertEqual(connection.execute("PRAGMA foreign_keys").fetchone()[0], 0)
        finally:
            connection.close()

    def test_invalid_foreign_key_is_rejected_with_foreign_keys_enabled(self):
        stimulus = StimulusManager(self.store).register("テスト")
        connection = sqlite3.connect(self.db_path)
        try:
            connection.execute("PRAGMA foreign_keys = ON")
            with self.assertRaises(sqlite3.IntegrityError):
                connection.execute(
                    "INSERT INTO agent (purpose_id, stimulus_id, created_at, state) VALUES (?, ?, ?, ?)",
                    ("PX99", stimulus.stimulus_id, "2026-01-01T00:00:00Z", "active"),
                )
            connection.rollback()
        finally:
            connection.close()

    def test_end_to_end_and_p000_fallback(self):
        controller = ExperimentController(self.root, self.root / "normal.sqlite3")
        controller.prepare_experiment()

        def fake_urlopen(request, timeout):
            payload = json.loads(request.data.decode("utf-8"))
            if payload.get("format") == "json":
                return self.llm_response(["P001"])
            return self.ollama_response("まずは興味のあることを考えてみよう。")

        with patch(
            "purpose_selector.urllib.request.urlopen",
            side_effect=fake_urlopen,
        ):
            result = controller.run_experiment(" 今日は試験です\n")
        self.assertTrue(result.success, result.error_info)
        self.assertEqual(len(result.purpose_ids), 1)
        self.assertEqual(result.purpose_ids, ("P001",))
        self.assertEqual(len(result.agents), 1)
        self.assertEqual(result.agent_response.agent, result.agents[0])
        self.assertEqual(result.agent_response.text, "まずは興味のあることを考えてみよう。")
        self.assertEqual(result.stimulus.content, " 今日は試験です\n")
        display_data = []
        while not controller.display_queue.empty():
            display_data.append(controller.display_queue.get_nowait())
        final_data = display_data[-1]
        self.assertEqual(final_data.agent_response, result.agent_response)
        self.assertEqual(
            Workbench._format_conversation(result.stimulus, final_data.agent_response),
            "ユーザー：\n「 今日は試験です\n」\n\nAgent：\n「まずは興味のあることを考えてみよう。」",
        )

        fallback_path = self.root / "fallback.sqlite3"
        store = SQLiteStore(fallback_path)
        store.register_purposes(load_purpose_catalog(self.purpose_file))
        fallback_stimulus = StimulusManager(store).register("fallback test")
        fallback_agents = AgentManager(fallback_path, store).create_agents(fallback_stimulus.stimulus_id, ())
        self.assertEqual(len(fallback_agents), 1)
        self.assertEqual(fallback_agents[0].purpose_id, "P000")

    def test_worker_thread_and_display_queue(self):
        controller = ExperimentController(self.root, self.root / "threaded.sqlite3")
        controller.prepare_experiment()
        results = []
        with patch(
            "purpose_selector.urllib.request.urlopen",
            side_effect=lambda request, timeout: (
                self.llm_response(["P001"])
                if json.loads(request.data.decode("utf-8")).get("format") == "json"
                else self.ollama_response("応答です")
            ),
        ):
            worker = threading.Thread(target=lambda: results.append(controller.run_experiment("queue test")))
            worker.start()
            worker.join(timeout=5)
        self.assertFalse(worker.is_alive())
        self.assertTrue(results[0].success, results[0].error_info)
        events = []
        while not controller.display_queue.empty():
            events.append(controller.display_queue.get_nowait().event.status)
        self.assertIn("受付", events)
        self.assertIn("処理中", events)
        self.assertIn("完了", events)

    def test_failed_stage_stops_later_work_and_keeps_saved_stimulus(self):
        controller = ExperimentController(self.root, self.root / "failure.sqlite3")
        controller.prepare_experiment()

        def fail_selection(_stimulus):
            raise RuntimeError("controlled selector failure")

        controller.selector.select = fail_selection
        result = controller.run_experiment("persist before failure")
        self.assertFalse(result.success)
        self.assertEqual(result.failed_stage, "Purpose")
        connection = sqlite3.connect(controller.database_path)
        try:
            self.assertEqual(connection.execute("SELECT COUNT(*) FROM stimulus").fetchone()[0], 1)
            self.assertEqual(connection.execute("SELECT COUNT(*) FROM agent").fetchone()[0], 0)
        finally:
            connection.close()

    def test_invalid_llm_output_fails_controller_at_purpose_stage(self):
        controller = ExperimentController(self.root, self.root / "invalid_selection.sqlite3")
        controller.prepare_experiment()
        invalid_response = io.BytesIO(json.dumps({"response": "not-json"}).encode("utf-8"))
        with patch("purpose_selector.urllib.request.urlopen", return_value=invalid_response):
            result = controller.run_experiment("LLM response failure")
        self.assertFalse(result.success)
        self.assertEqual(result.failed_stage, "Purpose")
        self.assertIn("PurposeSelectionError", result.error_info)
        connection = sqlite3.connect(controller.database_path)
        try:
            self.assertEqual(connection.execute("SELECT COUNT(*) FROM stimulus").fetchone()[0], 1)
            self.assertEqual(connection.execute("SELECT COUNT(*) FROM agent").fetchone()[0], 0)
        finally:
            connection.close()

    def test_agent_response_failure_records_stage_and_keeps_saved_agent(self):
        controller = ExperimentController(self.root, self.root / "response_failure.sqlite3")
        controller.prepare_experiment()
        controller.selector.select = lambda _stimulus: ("P001",)
        with patch.object(
            controller.agent_responder,
            "respond",
            side_effect=AgentResponseError("Could not connect to Ollama API: connection refused"),
        ):
            result = controller.run_experiment("response failure")

        self.assertFalse(result.success)
        self.assertEqual(result.failed_stage, "Agent応答")
        self.assertIn("AgentResponseError", result.error_info)
        self.assertIsNone(result.agent_response)
        connection = sqlite3.connect(controller.database_path)
        try:
            self.assertEqual(connection.execute("SELECT COUNT(*) FROM stimulus").fetchone()[0], 1)
            self.assertEqual(connection.execute("SELECT COUNT(*) FROM agent").fetchone()[0], 1)
        finally:
            connection.close()
        failure_data = None
        while not controller.display_queue.empty():
            data = controller.display_queue.get_nowait()
            if data.event.status == "失敗":
                failure_data = data
        self.assertIsNotNone(failure_data)
        self.assertEqual(failure_data.event.stage, "Agent応答")
        self.assertIn("connection refused", failure_data.event.error_info)


if __name__ == "__main__":
    unittest.main()
