"""Context budget tests for the conversation evaluation / correction flow."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agent_responder import AgentResponder
from experiment_controller import ExperimentController
from models import Agent, ConversationTurn, Purpose, Stimulus
from purpose_catalog_loader import load_purpose_catalog
from sqlite_store import SQLiteStore

PURPOSES = [
    {"purpose_id": "P000", "name": "分からないことを整理する", "description": "分からないことを整理する"},
    {"purpose_id": "P001", "name": "探索する", "description": "知らないことを知りたい"},
    {"purpose_id": "P002", "name": "休息する", "description": "休みたい"},
    {"purpose_id": "P003", "name": "誰かと過ごす", "description": "交流したい"},
    {"purpose_id": "P004", "name": "現実的に考える", "description": "制約を確認したい"},
    {"purpose_id": "P005", "name": "行動を決める", "description": "次を決めたい"},
]

STIMULUS = Stimulus(100, "今回の入力です", "2026-01-01T00:00:00Z")
AGENT = Agent(1, "P000", 1, "2026-01-01T00:00:00Z")
PURPOSE = Purpose("P000", "unused", "unused")

OK_EVALUATION = "判定: OK\n\n問題点:\nなし\n\n修正指示:\nなし"


def ng_evaluation(filler=""):
    return (
        "判定: NG\n\n問題点:\n"
        "1. 評価項目: 意図への適合\n"
        "   該当箇所: 「元回答」\n"
        f"   根拠: 利用者の質問と異なる。{filler}\n"
        "   問題: 質問に答えていない。\n\n"
        "修正指示:\n"
        "1. 変更内容: 質問に直接答える。\n"
        "   維持する内容: 文体を維持する。"
    )


def _history(count, user_chars=80, answer_chars=300):
    return tuple(
        ConversationTurn(
            turn_id=index,
            conversation_id="conversation",
            turn_number=index,
            ai_mode_id="conversation",
            prompt_id="PROMPT_CONVERSATION_V2",
            purpose_id="P000",
            stimulus=Stimulus(index, "あ" * user_chars, "2026-01-01T00:00:00Z"),
            status="completed",
            started_at="2026-01-01T00:00:00Z",
            response_text="い" * answer_chars,
            agent_id=index,
        )
        for index in range(1, count + 1)
    )


class EvaluationHistorySelectionTests(unittest.TestCase):
    def setUp(self):
        patcher = patch.object(AgentResponder, "CONVERSATION_PROMPT_VERSION", "v2")
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_evaluation_selection_keeps_every_evaluation_prompt_in_budget(self):
        responder = AgentResponder(context_length=4096, search_enabled=False)
        history = _history(10, 30, 150)
        base, _ = responder.select_shared_history(STIMULUS, history)
        selected, omitted = responder.select_shared_history(
            STIMULUS, history, evaluation_enabled=True
        )
        self.assertLess(len(selected), len(base))
        self.assertEqual(len(selected) + omitted, len(history))
        for prompt, reserve in responder._evaluation_worst_case_prompts(STIMULUS, selected):
            self.assertTrue(responder._fits_context(prompt, reserve))
        # Maximal: one more (older) turn would break the evaluation budget.
        if omitted:
            bigger = history[omitted - 1:]
            self.assertFalse(
                all(
                    responder._fits_context(prompt, reserve)
                    for prompt, reserve in responder._evaluation_worst_case_prompts(
                        STIMULUS, bigger
                    )
                )
            )

    def test_large_context_keeps_the_same_history_with_or_without_evaluation(self):
        responder = AgentResponder(context_length=16384, search_enabled=False)
        history = _history(10)
        self.assertEqual(
            responder.select_shared_history(STIMULUS, history),
            responder.select_shared_history(STIMULUS, history, evaluation_enabled=True),
        )

    def test_default_selection_ignores_evaluation_budget(self):
        responder = AgentResponder(context_length=4096, search_enabled=False)
        history = _history(10, 30, 150)
        self.assertEqual(
            responder.select_shared_history(STIMULUS, history),
            responder.select_shared_history(STIMULUS, history, evaluation_enabled=False),
        )

    def test_selection_falls_back_when_evaluation_cannot_fit_even_without_history(self):
        probe = AgentResponder(context_length=4096, search_enabled=False)
        base_need = max(
            probe._estimate_tokens(probe._conversation_prompt(STIMULUS, ()))
            + probe.FINAL_RESPONSE_RESERVE,
            probe._estimate_tokens(
                probe._deep_analysis_prompt(STIMULUS, (), include_search_directive=False)
            )
            + probe.ANALYSIS_RESPONSE_RESERVE,
            probe._estimate_tokens(
                probe._deep_final_prompt(
                    STIMULUS, (), probe._placeholder_text(probe.ANALYSIS_RESPONSE_RESERVE)
                )
            )
            + probe.FINAL_RESPONSE_RESERVE,
        )
        evaluation_need = max(
            probe._estimate_tokens(prompt) + reserve
            for prompt, reserve in probe._evaluation_worst_case_prompts(STIMULUS, ())
        )
        self.assertLess(base_need, evaluation_need)
        responder = AgentResponder(context_length=base_need, search_enabled=False)
        history = _history(3, 5, 5)
        selected, omitted = responder.select_shared_history(
            STIMULUS, history, evaluation_enabled=True
        )
        # The evaluation budget cannot be met, so only the answer-generation budget applies.
        self.assertEqual(
            (selected, omitted), responder.select_shared_history(STIMULUS, history)
        )


class EvaluationRuntimeBudgetTests(unittest.TestCase):
    """The exact prompts are re-checked before each evaluation step (history is empty)."""

    def setUp(self):
        patcher = patch.object(AgentResponder, "CONVERSATION_PROMPT_VERSION", "v2")
        patcher.start()
        self.addCleanup(patcher.stop)
        self.responder = AgentResponder(context_length=4096, search_enabled=False)

    def _run(self, outputs):
        calls = []

        def fake(prompt, num_predict=None, use_conversation_options=False):
            calls.append((num_predict, prompt))
            return outputs[len(calls) - 1]

        with patch.object(self.responder, "_request_llm", side_effect=fake):
            response, _ = self.responder.respond_for_mode(
                STIMULUS, AGENT, PURPOSE, (), "conversation", 0, True
            )
        return response, calls

    def test_initial_evaluation_that_does_not_fit_is_skipped(self):
        initial = "あ" * 1500
        prompt = self.responder._evaluation_prompt(STIMULUS, (), initial)
        self.assertFalse(
            self.responder._fits_context(prompt, self.responder.EVALUATION_MAX_OUTPUT_TOKENS)
        )
        response, calls = self._run([initial])
        outcome = response.evaluation
        self.assertEqual(len(calls), 1)
        self.assertEqual(response.text, initial)
        self.assertEqual(outcome.evaluation_status, "evaluation_skipped_budget")
        self.assertEqual(outcome.final_source, "initial")
        self.assertFalse(outcome.correction_performed)
        self.assertEqual(outcome.llm_call_count, 1)
        self.assertTrue(outcome.failure_reason.startswith("context_budget:evaluation"))

    def test_correction_that_does_not_fit_returns_the_initial_answer(self):
        initial = "元の回答です。"
        evaluation = ng_evaluation("あ" * 1200)
        response, calls = self._run([initial, evaluation])
        outcome = response.evaluation
        self.assertEqual(len(calls), 2)  # answer + evaluation only
        self.assertEqual(response.text, initial)
        self.assertEqual(outcome.evaluation_status, "ng")
        self.assertFalse(outcome.correction_performed)
        self.assertIsNone(outcome.corrected_text)
        self.assertEqual(outcome.final_source, "initial")
        self.assertEqual(outcome.llm_call_count, 2)
        self.assertTrue(outcome.failure_reason.startswith("context_budget:correction"))

    def test_re_evaluation_that_does_not_fit_returns_the_initial_answer(self):
        initial = "元の回答です。"
        corrected = "あ" * 1500
        response, calls = self._run([initial, ng_evaluation(), corrected])
        outcome = response.evaluation
        self.assertEqual(len(calls), 3)  # answer + evaluation + correction; no re-evaluation
        self.assertEqual(response.text, initial)
        self.assertEqual(outcome.evaluation_status, "ng")
        self.assertTrue(outcome.correction_performed)
        self.assertEqual(outcome.corrected_text, corrected)  # kept for the log
        self.assertEqual(outcome.final_source, "initial")
        self.assertEqual(outcome.llm_call_count, 3)
        self.assertTrue(outcome.failure_reason.startswith("context_budget:re_evaluation"))

    def test_normal_flow_is_unchanged_when_everything_fits(self):
        response, calls = self._run(["元の回答です。", ng_evaluation(), "修正後です。", OK_EVALUATION])
        outcome = response.evaluation
        self.assertEqual(len(calls), 4)
        self.assertEqual(response.text, "修正後です。")
        self.assertEqual(outcome.final_source, "corrected")
        self.assertIsNone(outcome.failure_reason)
        response, calls = self._run(["元の回答です。", OK_EVALUATION])
        self.assertEqual(len(calls), 2)
        self.assertEqual(response.text, "元の回答です。")
        self.assertEqual(response.evaluation.evaluation_status, "ok")


class ControllerHistorySelectionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="toto2_eval_budget_test_")
        root = Path(self.temp.name)
        (root / "data").mkdir()
        purpose_path = root / "data" / "purposes.json"
        purpose_path.write_text(json.dumps(PURPOSES, ensure_ascii=False), encoding="utf-8")
        database_path = root / "toto2.sqlite3"
        store = SQLiteStore(database_path)
        store.register_purposes(load_purpose_catalog(purpose_path))
        self.controller = ExperimentController(root, database_path)
        self.controller.prepare_experiment()

    def tearDown(self):
        self.temp.cleanup()

    def _selection_flags(self, mode, evaluation_enabled):
        responder = self.controller.agent_responder
        original = responder.select_shared_history
        flags = []

        def wrapper(stimulus, history, evaluation_enabled=False):
            flags.append(evaluation_enabled)
            return original(stimulus, history, evaluation_enabled)

        with patch.object(responder, "select_shared_history", side_effect=wrapper), patch.object(
            responder, "_request_llm", return_value="応答です。"
        ), patch.object(
            responder, "_request_llm_with_metadata", return_value=("要点です。", 10)
        ):
            result = self.controller.run_conversation_turn(
                "こんにちは", mode, evaluation_enabled=evaluation_enabled
            )
        self.assertTrue(result.success, result.error_info)
        return flags

    def test_evaluation_flag_is_passed_to_history_selection_only_for_conversation_mode(self):
        self.assertEqual(self._selection_flags("conversation", True), [True])
        self.assertEqual(self._selection_flags("conversation", False), [False])
        self.assertEqual(self._selection_flags("deep_thinking", False), [False])


if __name__ == "__main__":
    unittest.main()
