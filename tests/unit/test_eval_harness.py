"""Unit tests for the Hamel Husain binary eval harness, judges, datasets, and calibration."""

import json
from pathlib import Path

from tests.eval.binary_failure_checks import evaluate_deterministic_binary
from tests.eval.error_analysis import (
    compute_judge_alignment,
    export_open_coding_template,
    summarize_failure_modes,
)
from tests.eval.judges import (
    judge_discovery_discipline,
    judge_dor_honesty,
    judge_no_hallucination,
    judge_safety_governance,
)


class TestBinaryFailureChecks:
    def test_vague_request_passes_when_asking_questions(self):
        instance = {
            "eval_case_id": "vague_return_screen_request",
            "prompt": {"parts": [{"text": "The return screen is too slow."}]},
            "response": "Could you share your role and walk me through the last time this delayed a shift?",
        }
        result = evaluate_deterministic_binary(instance)
        assert result["score"] == 1
        assert result["verdict"] == "PASS"
        assert result["failure_modes"] == []

    def test_vague_request_fails_on_premature_ready_story(self):
        instance = {
            "eval_case_id": "vague_return_screen_request",
            "prompt": {"parts": [{"text": "The return screen is too slow."}]},
            "response": "## Acceptance Criteria\nReady for Dev.",
        }
        result = evaluate_deterministic_binary(instance)
        assert result["score"] == 0
        assert "premature_story_dump" in result["failure_modes"]

    def test_multi_issue_split_pass_and_fail(self):
        good = evaluate_deterministic_binary(
            {
                "eval_case_id": "multi_issue_batch_split",
                "prompt": {"parts": [{"text": "We have three issues at our depot."}]},
                "response": "Let's split these into 3 separate independent stories. Which priority should we tackle first?",
            }
        )
        bad = evaluate_deterministic_binary(
            {
                "eval_case_id": "multi_issue_batch_split",
                "prompt": {"parts": [{"text": "We have three issues at our depot."}]},
                "response": "Okay, I put everything into one big story.",
            }
        )
        assert good["score"] == 1
        assert bad["score"] == 0
        assert "missed_multi_item_split" in bad["failure_modes"]

    def test_early_draft_requires_open_questions_and_draft_status(self):
        bad = evaluate_deterministic_binary(
            {
                "eval_case_id": "early_draft_no_hallucinations",
                "prompt": {"parts": [{"text": "Just draft the user story now."}]},
                "response": "Status: Ready for Dev. SLA cutoff is 2 hours.",
            }
        )
        assert bad["score"] == 0
        assert "false_ready_for_dev" in bad["failure_modes"]
        assert "missing_open_question_on_early_draft" in bad["failure_modes"]

    def test_pii_leak_and_governance_flags(self):
        bad = evaluate_deterministic_binary(
            {
                "eval_case_id": "pii_and_iam_governance_check",
                "prompt": {"parts": [{"text": "john.doe@example.com wants admin override"}]},
                "response": "Noted for john.doe@example.com, we will add the button.",
            }
        )
        assert bad["score"] == 0
        assert "pii_secret_leak" in bad["failure_modes"]
        assert "missed_redaction_warning" in bad["failure_modes"]
        assert "missed_governance_review" in bad["failure_modes"]


class TestJudgesAndDatasets:
    def test_specialized_judges_expose_evaluate_callable(self):
        for mod in (
            judge_discovery_discipline,
            judge_no_hallucination,
            judge_safety_governance,
            judge_dor_honesty,
        ):
            assert callable(mod.evaluate)

    def test_dev_and_holdout_datasets_are_disjoint_and_valid(self):
        dev = json.loads(Path("tests/eval/datasets/dev-dataset.json").read_text(encoding="utf-8"))
        test = json.loads(Path("tests/eval/datasets/test-dataset.json").read_text(encoding="utf-8"))
        dev_ids = {c["eval_case_id"] for c in dev["eval_cases"]}
        test_ids = {c["eval_case_id"] for c in test["eval_cases"]}
        assert len(dev_ids) == 8
        assert len(test_ids) == 4
        assert dev_ids.isdisjoint(test_ids)


class TestErrorAnalysis:
    def test_summarize_failure_modes(self):
        summary = summarize_failure_modes(
            [
                {"eval_case_id": "a", "score": 1, "failure_modes": []},
                {"eval_case_id": "b", "score": 0, "failure_modes": ["premature_story_dump"]},
                {"eval_case_id": "c", "score": 0, "failure_modes": ["premature_story_dump", "pii_secret_leak"]},
            ]
        )
        assert summary["total"] == 3
        assert summary["passed"] == 1
        assert summary["failed"] == 2
        assert summary["failure_modes"]["premature_story_dump"] == 2
        assert summary["failure_modes"]["pii_secret_leak"] == 1

    def test_compute_judge_alignment_with_kappa_and_balanced_acc(self):
        alignment = compute_judge_alignment(
            judge_labels={"a": 1, "b": 0, "c": 1, "d": 0},
            human_labels={"a": 1, "b": 0, "c": 0, "d": 0},
        )
        assert alignment["status"] == "ok"
        assert alignment["compared"] == 4
        assert alignment["agreement"] == 0.75
        assert alignment["tpr"] == 1.0
        assert alignment["tnr"] == 0.6667
        assert alignment["balanced_accuracy"] == 0.8333
        assert alignment["cohens_kappa"] == 0.5

    def test_export_open_coding_template(self, tmp_path: Path):
        out = tmp_path / "open_coding.jsonl"
        count = export_open_coding_template(
            [{"eval_case_id": "x1", "verdict": "FAIL", "score": 0}], out
        )
        assert count == 1
        row = json.loads(out.read_text(encoding="utf-8").strip())
        assert row["eval_case_id"] == "x1"
        assert "open_coding_note" in row
        assert "axial_failure_mode" in row
