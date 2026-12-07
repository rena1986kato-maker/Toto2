"""Conversation persistence and mode-aware response tests."""

import io
import json
import sqlite3
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agent_manager import AgentManager
from agent_responder import AgentResponder
from experiment_controller import ExperimentController
from models import ConversationTurn, Purpose, Stimulus
from purpose_catalog_loader import load_purpose_catalog
from sqlite_store import SQLiteStore
from web_app import create_web_server


PURPOSES = [
    {"purpose_id": "P000", "name": "分からないことを整理する", "description": "分からないことを整理する"},
    {"purpose_id": "P001", "name": "探索する", "description": "知らないことを知りたい、調べたい"},
    {"purpose_id": "P002", "name": "休息する", "description": "休みたい、負担を減らしたい"},
    {"purpose_id": "P003", "name": "誰かと過ごす", "description": "他者と関わりたい、交流したい"},
    {"purpose_id": "P004", "name": "現実的に考える", "description": "制約や実現性を確認したい"},
    {"purpose_id": "P005", "name": "行動を決める", "description": "次に何をするか決めたい"},
]


class ConversationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="toto2_conversation_test_")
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
        self.conversations = self.controller.conversation_manager

    def tearDown(self):
        self.temp.cleanup()

    @staticmethod
    def response(text, **metadata):
        return io.BytesIO(
            json.dumps({"response": text, **metadata}).encode("utf-8")
        )

    def test_schema_migration_and_purpose_registration_are_idempotent(self):
        self.store.migrate()
        self.store.register_purposes(self.purposes)
        connection = sqlite3.connect(self.database_path)
        try:
            self.assertEqual(connection.execute("PRAGMA user_version").fetchone()[0], 2)
            self.assertEqual(connection.execute("SELECT COUNT(*) FROM purpose").fetchone()[0], 6)
            tables = {
                row[0]
                for row in connection.execute(
                    "SELECT name FROM sqlite_master WHERE type = 'table'"
                )
            }
            self.assertTrue(
                {
                    "conversation",
                    "conversation_turn",
                    "conversation_message",
                    "conversation_comparison",
                    "conversation_comparison_result",
                }
                <= tables
            )
        finally:
            connection.close()

        changed_catalog = list(self.purposes)
        changed_catalog[0] = Purpose("P000", "違う定義", "定義の不一致")
        with self.assertRaisesRegex(ValueError, "definitions differ"):
            self.store.register_purposes(changed_catalog)

    def test_schema_v1_upgrade_preserves_conversation_data(self):
        conversation = self.conversations.create_conversation()
        self._seed_completed_turn(
            conversation.conversation_id, 1, "移行前の入力", "移行前の応答"
        )
        connection = sqlite3.connect(self.database_path)
        try:
            connection.execute("DROP TABLE conversation_comparison_result")
            connection.execute("DROP TABLE conversation_comparison")
            connection.execute("PRAGMA user_version = 1")
            connection.commit()
        finally:
            connection.close()

        self.store.migrate()
        turns = self.conversations.get_turns(conversation.conversation_id)
        self.assertEqual(turns[0].stimulus.content, "移行前の入力")
        self.assertEqual(turns[0].response_text, "移行前の応答")
        connection = sqlite3.connect(self.database_path)
        try:
            self.assertEqual(
                connection.execute("PRAGMA user_version").fetchone()[0],
                2,
            )
        finally:
            connection.close()

    def test_conversation_mode_uses_one_call_p000_and_survives_restart(self):
        calls = []

        def fake_urlopen(request, timeout):
            self.assertGreater(timeout, 0)
            payload = json.loads(request.data.decode("utf-8"))
            calls.append(payload)
            self.assertEqual(payload["model"], "qwen3.5:4b")
            self.assertFalse(payload["stream"])
            self.assertFalse(payload["think"])
            self.assertNotIn("P000", payload["prompt"])
            self.assertNotIn("分からないことを整理する", payload["prompt"])
            self.assertIn("不確かな事実や固有名詞の意味を創作せず", payload["prompt"])
            self.assertIn("誤りを指摘されたら認めて訂正", payload["prompt"])
            return self.response("会話を続ける返答です。")

        self.controller.selector.select = lambda *_: self.fail("PurposeSelector must not run")
        with patch("agent_responder.urllib.request.urlopen", side_effect=fake_urlopen):
            result = self.controller.run_conversation_turn(
                "今日の予定を考えたい", "conversation"
            )

        self.assertTrue(result.success, result.error_info)
        self.assertEqual(len(calls), 1)
        self.assertEqual(result.purpose_ids, ("P000",))
        self.assertEqual(result.agents[0].purpose_id, "P000")
        self.assertEqual(result.agent_response.text, "会話を続ける返答です。")
        turn = self.conversations.get_turns(result.conversation_id)[0]
        self.assertEqual(turn.status, "completed")
        self.assertEqual(turn.response_text, "会話を続ける返答です。")
        self.assertEqual(turn.stimulus.content, "今日の予定を考えたい")

        connection = sqlite3.connect(self.database_path)
        try:
            user_message = connection.execute(
                "SELECT content, stimulus_id FROM conversation_message "
                "WHERE turn_id = ? AND speaker_type = 'user'",
                (result.turn_id,),
            ).fetchone()
            self.assertIsNone(user_message[0])
            self.assertEqual(user_message[1], turn.stimulus.stimulus_id)
        finally:
            connection.close()

        reopened = ExperimentController(self.root, self.database_path)
        reopened.prepare_experiment()
        resumed = reopened.conversation_manager.get_turns(result.conversation_id)
        self.assertEqual(resumed[0].response_text, "会話を続ける返答です。")
        self.assertEqual(resumed[0].stimulus.content, "今日の予定を考えたい")

    def test_deep_thinking_uses_two_calls_and_ordered_shared_history(self):
        with patch(
            "agent_responder.urllib.request.urlopen",
            return_value=self.response("前のAgent応答です。"),
        ):
            previous = self.controller.run_conversation_turn(
                "最初の利用者メッセージ", "conversation"
            )
        self.assertTrue(previous.success, previous.error_info)
        calls = []

        def fake_urlopen(request, timeout):
            self.assertGreater(timeout, 0)
            payload = json.loads(request.data.decode("utf-8"))
            calls.append(payload)
            if len(calls) == 1:
                self.assertIn("意図・背景", payload["prompt"])
                self.assertIn("300字程度", payload["prompt"])
                self.assertEqual(
                    payload["options"]["num_predict"],
                    AgentResponder.ANALYSIS_MAX_OUTPUT_TOKENS,
                )
                return self.response("意図: 続きの話題。", eval_count=12)
            self.assertIn("回答用の整理要点", payload["prompt"])
            return self.response("整理した最終回答です。", eval_count=20)

        with patch("agent_responder.urllib.request.urlopen", side_effect=fake_urlopen):
            result = self.controller.run_conversation_turn(
                "次の利用者メッセージ",
                "deep_thinking",
                previous.conversation_id,
            )

        self.assertTrue(result.success, result.error_info)
        self.assertEqual(len(calls), 2)
        for call in calls:
            prompt = call["prompt"]
            self.assertNotIn("P000", prompt)
            self.assertNotIn("分からないことを整理する", prompt)
            self.assertIn("最初の利用者メッセージ", prompt)
            self.assertIn("前のAgent応答です。", prompt)
            self.assertIn("次の利用者メッセージ", prompt)
        self.assertIn("会話で確認できる事実と推論の区別", calls[0]["prompt"])
        self.assertIn("固有名詞", calls[1]["prompt"])
        self.assertEqual(result.agents[0].purpose_id, "P000")
        self.assertEqual(result.agent_response.text, "整理した最終回答です。")

    def test_deep_thinking_uses_actual_analysis_tokens_instead_of_character_estimate(self):
        analysis = "あ" * 500
        self.assertGreater(
            AgentResponder._estimate_tokens(analysis),
            AgentResponder.ANALYSIS_RESPONSE_RESERVE,
        )
        calls = []

        def fake_urlopen(request, timeout):
            self.assertGreater(timeout, 0)
            payload = json.loads(request.data.decode("utf-8"))
            calls.append(payload)
            if len(calls) == 1:
                return self.response(analysis, eval_count=300)
            return self.response("実トークン数を使った最終回答です。", eval_count=15)

        with patch("agent_responder.urllib.request.urlopen", side_effect=fake_urlopen):
            result = self.controller.run_conversation_turn(
                "考えを整理したい", "deep_thinking"
            )

        self.assertTrue(result.success, result.error_info)
        self.assertEqual(len(calls), 2)
        self.assertEqual(
            calls[0]["options"]["num_predict"],
            AgentResponder.ANALYSIS_MAX_OUTPUT_TOKENS,
        )
        self.assertEqual(
            result.agent_response.text,
            "実トークン数を使った最終回答です。",
        )

    def _seed_completed_turn(self, conversation_id, number, content, response):
        turn_id, _, stimulus = self.store.start_conversation_turn(
            conversation_id,
            "conversation",
            AgentResponder.MODE_PROMPT_IDS["conversation"],
            "P000",
            content,
            f"2026-01-01T00:{number:02d}:00Z",
        )
        agent = AgentManager(self.database_path, self.store).create_agents(
            stimulus.stimulus_id, ("P000",)
        )[0]
        self.store.complete_conversation_turn(
            turn_id,
            agent,
            response,
            f"2026-01-01T00:{number:02d}:30Z",
        )

    def test_history_is_limited_ordered_completed_only_and_conversation_scoped(self):
        first = self.conversations.create_conversation()
        second = self.conversations.create_conversation()
        for number in range(1, 13):
            self._seed_completed_turn(
                first.conversation_id, number, f"入力{number}", f"応答{number}"
            )
        self._seed_completed_turn(second.conversation_id, 1, "別会話", "別応答")

        newest_first = self.conversations.get_turns(first.conversation_id, limit=10)
        self.assertEqual([turn.turn_number for turn in newest_first], list(range(12, 2, -1)))
        llm_history = self.conversations.get_llm_history(first.conversation_id, limit=10)
        self.assertEqual([turn.turn_number for turn in llm_history], list(range(3, 13)))
        self.assertTrue(all(turn.status == "completed" for turn in llm_history))
        self.assertNotIn("別会話", [turn.stimulus.content for turn in llm_history])

    def test_context_truncation_is_recorded_and_full_history_is_retained(self):
        conversation = self.conversations.create_conversation()
        self._seed_completed_turn(conversation.conversation_id, 1, "古い入力" * 150, "古い応答" * 150)
        with patch("agent_responder.urllib.request.urlopen", return_value=self.response("返答")):
            result = self.controller.run_conversation_turn(
                "新しい入力", "conversation", conversation.conversation_id
            )
        self.assertTrue(result.success, result.error_info)
        self.assertGreater(result.context_truncated_turns, 0)
        latest = self.conversations.get_turns(conversation.conversation_id)[0]
        self.assertEqual(latest.context_truncated_turns, result.context_truncated_turns)
        self.assertEqual(len(self.conversations.get_llm_history(conversation.conversation_id)), 2)

    def test_mode_comparison_persists_both_results_without_changing_normal_history(self):
        with patch(
            "agent_responder.urllib.request.urlopen",
            return_value=self.response("比較前の応答"),
        ):
            previous = self.controller.run_conversation_turn(
                "比較前の入力", "conversation"
            )
        self.assertTrue(previous.success, previous.error_info)

        calls = []

        def fake_urlopen(request, timeout):
            payload = json.loads(request.data.decode("utf-8"))
            calls.append(payload["prompt"])
            if "意図・背景" in payload["prompt"]:
                return self.response("意図: 同じ履歴を使う。", eval_count=8)
            if "回答用の整理要点" in payload["prompt"]:
                return self.response("熟考比較の回答")
            return self.response("会話比較の回答")

        with patch("agent_responder.urllib.request.urlopen", side_effect=fake_urlopen):
            comparison = self.controller.run_mode_comparison(
                "比較する入力", previous.conversation_id
            )

        self.assertEqual(comparison.status, "completed")
        self.assertEqual(comparison.history_turn_ids, (previous.turn_id,))
        self.assertEqual(
            [result.ai_mode_id for result in comparison.results],
            ["conversation", "deep_thinking"],
        )
        self.assertEqual(
            [result.response_text for result in comparison.results],
            ["会話比較の回答", "熟考比較の回答"],
        )
        self.assertEqual(len(calls), 3)
        for prompt in calls:
            self.assertIn("比較前の入力", prompt)
            self.assertIn("比較前の応答", prompt)
            self.assertIn("比較する入力", prompt)
        self.assertEqual(len(self.conversations.get_turns(previous.conversation_id)), 1)
        self.assertEqual(len(self.conversations.get_llm_history(previous.conversation_id)), 1)
        self.assertEqual(
            self.conversations.get_comparisons(previous.conversation_id)[0],
            comparison,
        )

        later_prompts = []

        def later_urlopen(request, timeout):
            later_prompts.append(json.loads(request.data.decode("utf-8"))["prompt"])
            return self.response("通常会話の次の回答")

        with patch("agent_responder.urllib.request.urlopen", side_effect=later_urlopen):
            later_turn = self.controller.run_conversation_turn(
                "比較後の通常入力", "conversation", previous.conversation_id
            )
        self.assertTrue(later_turn.success, later_turn.error_info)
        self.assertEqual(len(later_prompts), 1)
        self.assertIn("比較前の入力", later_prompts[0])
        self.assertNotIn("比較する入力", later_prompts[0])
        self.assertNotIn("会話比較の回答", later_prompts[0])
        self.assertNotIn("熟考比較の回答", later_prompts[0])

    def test_mode_comparison_persists_partial_failure_and_continues_other_mode(self):
        calls = []

        def fake_urlopen(request, timeout):
            calls.append(json.loads(request.data.decode("utf-8"))["prompt"])
            if len(calls) == 1:
                raise URLError("connection refused")
            if len(calls) == 2:
                return self.response("意図: 比較は続行。", eval_count=8)
            return self.response("熟考側は成功")

        with patch("agent_responder.urllib.request.urlopen", side_effect=fake_urlopen):
            comparison = self.controller.run_mode_comparison("片側失敗")

        self.assertEqual(comparison.status, "partial")
        self.assertEqual([result.status for result in comparison.results], ["failed", "completed"])
        self.assertIn("Could not connect to Ollama", comparison.results[0].error_info)
        self.assertEqual(comparison.results[1].response_text, "熟考側は成功")
        self.assertEqual(len(calls), 3)

    def test_llm_failure_persists_failed_turn_and_user_input(self):
        with patch(
            "agent_responder.urllib.request.urlopen",
            side_effect=URLError("connection refused"),
        ):
            result = self.controller.run_conversation_turn("失敗する入力", "conversation")
        self.assertFalse(result.success)
        self.assertEqual(result.failed_stage, "Agent応答")
        turn = self.conversations.get_turns(result.conversation_id)[0]
        self.assertEqual(turn.status, "failed")
        self.assertEqual(turn.failed_stage, "Agent応答")
        self.assertIn("Could not connect to Ollama", turn.error_info)
        self.assertEqual(turn.stimulus.content, "失敗する入力")
        self.assertIsNone(turn.response_text)

    def test_responder_keeps_the_same_prepared_history_for_both_modes(self):
        stimulus = Stimulus(100, "今回の入力", "2026-01-01T00:00:00Z")
        history = tuple(
            ConversationTurn(
                turn_id=index,
                conversation_id="conversation",
                turn_number=index,
                ai_mode_id="conversation",
                prompt_id="PROMPT_CONVERSATION_V1",
                purpose_id="P000",
                stimulus=Stimulus(index, f"入力{index}" * 100, "2026-01-01T00:00:00Z"),
                status="completed",
                started_at="2026-01-01T00:00:00Z",
                response_text=f"応答{index}" * 100,
                agent_id=index,
            )
            for index in range(1, 11)
        )
        responder = AgentResponder(context_length=4096)
        selected, omitted = responder.select_shared_history(stimulus, history)
        self.assertGreater(omitted, 0)
        self.assertEqual(selected, history[omitted:])
        self.assertEqual(selected[-1].turn_number, 10)
        self.assertLessEqual(len(selected), AgentResponder.HISTORY_TURN_LIMIT)

    def test_html_workbench_serves_page_and_conversation_api(self):
        conversation = self.conversations.create_conversation()
        server = create_web_server(self.controller, port=0)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base_url = f"http://127.0.0.1:{server.server_port}"
        try:
            with urlopen(base_url + "/", timeout=3) as response:
                page = response.read().decode("utf-8")
            self.assertIn("AIモード", page)
            self.assertIn("表示中の会話をコピー", page)
            self.assertIn("同じ履歴で両モードを比較", page)
            self.assertIn("viewport", page)

            with urlopen(base_url + "/favicon.ico", timeout=3) as response:
                self.assertEqual(response.status, 204)

            with urlopen(base_url + "/api/conversations", timeout=3) as response:
                payload = json.loads(response.read().decode("utf-8"))
            self.assertEqual(payload["conversations"][0]["conversation_id"], conversation.conversation_id)

            request = Request(
                base_url + "/api/turn",
                data=b"not-json",
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with self.assertRaises(HTTPError) as error:
                urlopen(request, timeout=3)
            self.assertEqual(error.exception.code, 400)
            error.exception.close()

            request = Request(
                base_url + "/api/turn",
                data=json.dumps(
                    {
                        "content": "HTTP経由の入力",
                        "ai_mode_id": "conversation",
                        "conversation_id": None,
                    },
                    ensure_ascii=False,
                ).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with patch(
                "agent_responder.urllib.request.urlopen",
                return_value=self.response("HTTP経由の応答です。"),
            ):
                with urlopen(request, timeout=3) as response:
                    result = json.loads(response.read().decode("utf-8"))
            self.assertTrue(result["success"])
            self.assertEqual(result["response"], "HTTP経由の応答です。")

            turns_url = (
                base_url
                + f"/api/conversations/{result['conversation_id']}/turns"
            )
            with urlopen(turns_url, timeout=3) as response:
                turns = json.loads(response.read().decode("utf-8"))["turns"]
            self.assertEqual(turns[0]["stimulus"], "HTTP経由の入力")
            self.assertEqual(turns[0]["response"], "HTTP経由の応答です。")

            compare_request = Request(
                base_url + "/api/compare",
                data=json.dumps(
                    {
                        "content": "HTTP比較入力",
                        "conversation_id": result["conversation_id"],
                    },
                    ensure_ascii=False,
                ).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with patch(
                "agent_responder.urllib.request.urlopen",
                side_effect=[
                    self.response("HTTP比較の会話回答"),
                    self.response("意図: HTTP比較。", eval_count=8),
                    self.response("HTTP比較の熟考回答"),
                ],
            ):
                with urlopen(compare_request, timeout=3) as response:
                    comparison = json.loads(response.read().decode("utf-8"))
            self.assertTrue(comparison["success"])
            self.assertEqual(comparison["status"], "completed")
            self.assertEqual(
                [item["ai_mode_id"] for item in comparison["results"]],
                ["conversation", "deep_thinking"],
            )
            comparisons_url = (
                base_url
                + f"/api/conversations/{result['conversation_id']}/comparisons"
            )
            with urlopen(comparisons_url, timeout=3) as response:
                saved_comparisons = json.loads(response.read().decode("utf-8"))["comparisons"]
            self.assertEqual(len(saved_comparisons), 1)
            self.assertEqual(saved_comparisons[0]["stimulus"], "HTTP比較入力")
            with urlopen(turns_url, timeout=3) as response:
                turns_after_comparison = json.loads(response.read().decode("utf-8"))["turns"]
            self.assertEqual(len(turns_after_comparison), 1)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=3)


if __name__ == "__main__":
    unittest.main()
