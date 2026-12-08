"""Tests for conversation answer evaluation and evaluation logging."""

import io
import json
import sqlite3
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError, URLError
from email.message import Message

import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agent_responder import AgentResponder
from conversation_evaluation_logger import ConversationEvaluationLogger
from experiment_controller import ExperimentController
from models import Purpose, Stimulus
from purpose_catalog_loader import load_purpose_catalog
from sqlite_store import SQLiteStore
from web_app import create_web_server


PURPOSES = [
    {"purpose_id": "P000", "name": "分からないことを整理する", "description": "分からないことを整理する"},
    {"purpose_id": "P001", "name": "探索する", "description": "知らないことを知りたい"},
    {"purpose_id": "P002", "name": "休息する", "description": "休みたい"},
    {"purpose_id": "P003", "name": "誰かと過ごす", "description": "交流したい"},
    {"purpose_id": "P004", "name": "現実的に考える", "description": "制約を確認したい"},
    {"purpose_id": "P005", "name": "行動を決める", "description": "次を決めたい"},
]

OK_EVALUATION = (
    "判定: OK\n\n"
    "問題点:\n"
    "なし\n\n"
    "修正指示:\n"
    "なし"
)

NG_EVALUATION = (
    "判定: NG\n\n"
    "問題点:\n"
    "1. 評価項目: 意図への適合\n"
    "   該当箇所: 「元回答」\n"
    "   根拠: 利用者は別の内容を尋ねている。\n"
    "   問題: 質問への直接的な答えになっていない。\n\n"
    "修正指示:\n"
    "1. 変更内容: 質問への直接的な回答に変更する。\n"
    "   維持する内容: 元回答の自然な文体を維持する。"
)


class ConversationEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="toto2_evaluation_test_")
        self.root = Path(self.temp.name)
        (self.root / "data").mkdir()
        purpose_path = self.root / "data" / "purposes.json"
        purpose_path.write_text(json.dumps(PURPOSES, ensure_ascii=False), encoding="utf-8")
        self.database_path = self.root / "toto2.sqlite3"
        self.store = SQLiteStore(self.database_path)
        self.purposes = load_purpose_catalog(purpose_path)
        self.store.register_purposes(self.purposes)
        self.controller = ExperimentController(self.root, self.database_path)
        self.controller.prepare_experiment()

    def tearDown(self):
        self.temp.cleanup()

    def test_workbench_has_evaluation_controls_without_evaluation_fields_in_api_ui(self):
        html = (ROOT / "src" / "web" / "index.html").read_text(encoding="utf-8")
        self.assertIn("回答評価を有効にする", html)
        self.assertIn("評価ログ一括ダウンロード", html)
        self.assertIn("evaluation_enabled", html)
        self.assertIn('modeSelect.value === "conversation"', html)
        self.assertNotIn("暫定回答", html)
        self.assertNotIn("評価NG", html)

    @staticmethod
    def response(text, **metadata):
        return io.BytesIO(
            json.dumps({"response": text, **metadata}).encode("utf-8")
        )

    def test_evaluation_off_makes_one_llm_call_and_logs_not_run(self):
        calls = []

        def fake_urlopen(request, timeout):
            calls.append(json.loads(request.data.decode("utf-8")))
            return self.response("初回回答です。")

        with patch("agent_responder.urllib.request.urlopen", side_effect=fake_urlopen):
            result = self.controller.run_conversation_turn(
                "評価OFFの確認",
                "conversation",
                evaluation_enabled=False,
            )

        self.assertTrue(result.success)
        self.assertEqual(result.agent_response.text, "初回回答です。")
        self.assertEqual(len(calls), 1)
        self.assertEqual(
            result.agent_response.evaluation.evaluation_status,
            "not_run",
        )

        log_files = list(
            (self.root / "logs" / "conversation_evaluation").glob("*.jsonl")
        )
        self.assertEqual(len(log_files), 1)
        record = json.loads(log_files[0].read_text(encoding="utf-8").strip())
        self.assertFalse(record["evaluation_enabled"])
        self.assertEqual(record["evaluation_status"], "not_run")
        self.assertIsNone(record["initial_evaluation"])
        self.assertIsNone(record["re_evaluation"])

    def test_initial_evaluation_ok_returns_initial_answer_in_two_calls(self):
        calls = []

        def fake_urlopen(request, timeout):
            payload = json.loads(request.data.decode("utf-8"))
            calls.append(payload)
            if len(calls) == 1:
                return self.response("初回回答です。")
            return self.response(OK_EVALUATION)

        with patch("agent_responder.urllib.request.urlopen", side_effect=fake_urlopen):
            result = self.controller.run_conversation_turn(
                "評価OKの確認",
                "conversation",
                evaluation_enabled=True,
            )

        self.assertTrue(result.success)
        self.assertEqual(result.agent_response.text, "初回回答です。")
        self.assertEqual(len(calls), 2)
        self.assertEqual(
            calls[1]["options"]["num_predict"],
            AgentResponder.EVALUATION_MAX_OUTPUT_TOKENS,
        )
        self.assertEqual(
            result.agent_response.evaluation.evaluation_status,
            "ok",
        )
        self.assertFalse(result.agent_response.evaluation.correction_performed)

    def test_initial_ng_corrected_answer_ok_returns_correction_in_four_calls(self):
        calls = []

        def fake_urlopen(request, timeout):
            payload = json.loads(request.data.decode("utf-8"))
            calls.append(payload)
            if len(calls) == 1:
                return self.response("元回答です。")
            if len(calls) == 2:
                return self.response(NG_EVALUATION)
            if len(calls) == 3:
                self.assertIn("修正前の回答", payload["prompt"])
                self.assertIn("元回答です。", payload["prompt"])
                self.assertIn("意図への適合", payload["prompt"])
                self.assertIn("維持する内容", payload["prompt"])
                return self.response("修正後の回答です。")
            return self.response(OK_EVALUATION)

        with patch("agent_responder.urllib.request.urlopen", side_effect=fake_urlopen):
            result = self.controller.run_conversation_turn(
                "修正して再評価",
                "conversation",
                evaluation_enabled=True,
            )

        self.assertTrue(result.success)
        self.assertEqual(result.agent_response.text, "修正後の回答です。")
        self.assertEqual(len(calls), 4)
        self.assertEqual(
            calls[2]["options"]["num_predict"],
            AgentResponder.CORRECTION_MAX_OUTPUT_TOKENS,
        )
        self.assertTrue(
            result.agent_response.evaluation.correction_performed
        )
        self.assertEqual(
            result.agent_response.evaluation.final_source,
            "corrected",
        )

    def test_initial_ng_re_evaluation_ng_returns_correction_without_loop(self):
        calls = []

        def fake_urlopen(request, timeout):
            payload = json.loads(request.data.decode("utf-8"))
            calls.append(payload)
            if len(calls) == 1:
                return self.response("元回答です。")
            if len(calls) == 2:
                return self.response(NG_EVALUATION)
            if len(calls) == 3:
                return self.response("修正後の暫定回答です。")
            return self.response(NG_EVALUATION)

        with patch("agent_responder.urllib.request.urlopen", side_effect=fake_urlopen):
            result = self.controller.run_conversation_turn(
                "再評価NG",
                "conversation",
                evaluation_enabled=True,
            )

        self.assertTrue(result.success)
        self.assertEqual(len(calls), 4)
        self.assertEqual(
            result.agent_response.text,
            "修正後の暫定回答です。",
        )
        self.assertEqual(
            result.agent_response.evaluation.final_source,
            "corrected_tentative",
        )

    def test_invalid_initial_evaluation_falls_back_to_initial_answer(self):
        calls = []

        def fake_urlopen(request, timeout):
            calls.append(json.loads(request.data.decode("utf-8")))
            if len(calls) == 1:
                return self.response("初回回答です。")
            return self.response("判定: MYSTERY\n問題点:\nなし")

        with patch("agent_responder.urllib.request.urlopen", side_effect=fake_urlopen):
            result = self.controller.run_conversation_turn(
                "評価形式不正",
                "conversation",
                evaluation_enabled=True,
            )

        self.assertTrue(result.success)
        self.assertEqual(result.agent_response.text, "初回回答です。")
        self.assertEqual(len(calls), 2)
        self.assertEqual(
            result.agent_response.evaluation.initial_evaluation.status,
            "evaluation_unusable",
        )

    def test_evaluation_parser_rejects_missing_duplicate_and_malformed_fields(self):
        invalid_texts = (
            "判定: OK",
            "判定: UNKNOWN\n問題点:\nなし\n修正指示:\nなし",
            "判定: NG\n問題点:\nなし\n修正指示:\nなし",
            "判定: NG\n判定: NG\n問題点:\nなし\n修正指示:\nなし",
            "判定: NG\n問題点:\n1. 評価項目:\n該当箇所:\n根拠:\n問題:\n修正指示:\n1. 変更内容:\n維持する内容:",
        )
        for raw in invalid_texts:
            with self.subTest(raw=raw):
                parsed = AgentResponder._parse_evaluation(raw)
                self.assertEqual(parsed.status, "evaluation_unusable")

    def test_evaluation_timeout_http_and_correction_failure_fall_back(self):
        cases = (
            ("evaluation_timeout", URLError("timed out")),
            ("evaluation_http", HTTPError("http://ollama", 500, "error", Message(), None)),
        )
        for name, failure in cases:
            with self.subTest(name=name):
                calls = {"count": 0}

                def fake_urlopen(request, timeout):
                    calls["count"] += 1
                    if calls["count"] == 1:
                        return self.response("初回回答です。")
                    raise failure

                with patch("agent_responder.urllib.request.urlopen", side_effect=fake_urlopen):
                    result = self.controller.run_conversation_turn(
                        f"{name}",
                        "conversation",
                        evaluation_enabled=True,
                    )
                self.assertTrue(result.success)
                self.assertEqual(result.agent_response.text, "初回回答です。")
                self.assertEqual(calls["count"], 2)

        calls = {"count": 0}

        def correction_failure(request, timeout):
            calls["count"] += 1
            if calls["count"] == 1:
                return self.response("初回回答です。")
            if calls["count"] == 2:
                return self.response(NG_EVALUATION)
            raise URLError("correction failed")

        with patch(
            "agent_responder.urllib.request.urlopen",
            side_effect=correction_failure,
        ):
            result = self.controller.run_conversation_turn(
                "修正生成失敗",
                "conversation",
                evaluation_enabled=True,
            )
        self.assertTrue(result.success)
        self.assertEqual(result.agent_response.text, "初回回答です。")
        self.assertEqual(calls["count"], 3)

    def test_re_evaluation_unusable_falls_back_to_initial_answer(self):
        calls = []

        def fake_urlopen(request, timeout):
            calls.append(json.loads(request.data.decode("utf-8")))
            if len(calls) == 1:
                return self.response("初回回答です。")
            if len(calls) == 2:
                return self.response(NG_EVALUATION)
            if len(calls) == 3:
                return self.response("修正回答です。")
            return self.response("判定: 不正")

        with patch("agent_responder.urllib.request.urlopen", side_effect=fake_urlopen):
            result = self.controller.run_conversation_turn(
                "再評価不能",
                "conversation",
                evaluation_enabled=True,
            )

        self.assertTrue(result.success)
        self.assertEqual(result.agent_response.text, "初回回答です。")
        self.assertEqual(len(calls), 4)
        self.assertEqual(
            result.agent_response.evaluation.final_source,
            "initial",
        )

    def test_deep_thinking_true_evaluation_flag_does_not_add_calls(self):
        calls = []

        def fake_urlopen(request, timeout):
            payload = json.loads(request.data.decode("utf-8"))
            calls.append(payload)
            if len(calls) == 1:
                return self.response("分析要点。\n検索語: なし", eval_count=12)
            return self.response("熟考回答です。")

        with patch("agent_responder.urllib.request.urlopen", side_effect=fake_urlopen):
            result = self.controller.run_conversation_turn(
                "熟考モード",
                "deep_thinking",
                evaluation_enabled=True,
            )

        self.assertTrue(result.success)
        self.assertEqual(result.agent_response.text, "熟考回答です。")
        self.assertEqual(len(calls), 2)
        self.assertIsNone(result.agent_response.evaluation)

    def test_api_rejects_non_boolean_evaluation_enabled(self):
        server = create_web_server(self.controller, "127.0.0.1", 0)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            import urllib.request

            request = urllib.request.Request(
                f"http://127.0.0.1:{server.server_address[1]}/api/turn",
                data=json.dumps(
                    {
                        "content": "確認",
                        "ai_mode_id": "conversation",
                        "evaluation_enabled": "true",
                    }
                ).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                urllib.request.urlopen(request, timeout=2)
                self.fail("Non-boolean evaluation_enabled was accepted")
            except urllib.error.HTTPError as exc:
                self.assertEqual(exc.code, 400)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

    def test_evaluation_logger_daily_append_cleanup_and_concurrent_write(self):
        temp = tempfile.TemporaryDirectory(prefix="toto2_eval_log_")
        logger = ConversationEvaluationLogger(
            Path(temp.name),
            retention_days=30,
        )
        errors = []

        def write(index):
            try:
                logger.append({"index": index, "message": "記録"})
            except Exception as exc:
                errors.append(exc)

        threads = [
            threading.Thread(target=write, args=(index,))
            for index in range(20)
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

        self.assertFalse(errors)
        files = logger.list_files()
        self.assertEqual(len(files), 1)
        lines = files[0].read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(lines), 20)

        old_name = "conversation_evaluation_2000-01-01.jsonl"
        (Path(temp.name) / old_name).write_text(
            "{}\n",
            encoding="utf-8",
        )
        logger2 = ConversationEvaluationLogger(
            Path(temp.name),
            retention_days=30,
        )
        self.assertFalse((Path(temp.name) / old_name).exists())
        temp.cleanup()

    def test_download_api_returns_500_without_read_exception_details(self):
        server_controller = ExperimentController(self.root, self.database_path)
        server_controller.evaluation_logger = type(
            "BrokenLogger",
            (),
            {"read_all": lambda self: (_ for _ in ()).throw(OSError("secret/path"))},
        )()
        server = create_web_server(server_controller, "127.0.0.1", 0)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            import urllib.request
            import urllib.error

            try:
                urllib.request.urlopen(
                    f"http://127.0.0.1:{server.server_address[1]}/api/conversation-evaluation-logs",
                    timeout=2,
                )
                self.fail("500 response was expected")
            except urllib.error.HTTPError as exc:
                self.assertEqual(exc.code, 500)
                body = exc.read().decode("utf-8")
                self.assertNotIn("secret/path", body)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

    def test_download_api_returns_headers_404_and_combines_all_files(self):
        temp = tempfile.TemporaryDirectory(prefix="toto2_eval_download_")
        logger = ConversationEvaluationLogger(Path(temp.name))
        server_controller = ExperimentController(
            self.root,
            self.database_path,
        )
        server_controller.evaluation_logger = logger
        server = create_web_server(server_controller, "127.0.0.1", 0)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base = f"http://127.0.0.1:{server.server_address[1]}"
        try:
            import urllib.request
            import urllib.error

            try:
                urllib.request.urlopen(
                    base + "/api/conversation-evaluation-logs",
                    timeout=2,
                )
                self.fail("404 response was expected")
            except urllib.error.HTTPError as exc:
                self.assertEqual(exc.code, 404)

            logger.append({"index": 1})
            logger.append({"index": 2})
            with urllib.request.urlopen(
                base + "/api/conversation-evaluation-logs",
                timeout=2,
            ) as response:
                self.assertEqual(
                    response.headers.get_content_type(),
                    "application/x-ndjson",
                )
                self.assertIn(
                    "attachment",
                    response.headers["Content-Disposition"],
                )
                self.assertEqual(
                    response.headers["Cache-Control"],
                    "no-store",
                )
                body = response.read().decode("utf-8")
            self.assertEqual(len(body.splitlines()), 2)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)
            temp.cleanup()
