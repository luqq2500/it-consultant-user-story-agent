"""Hamel Husain-style binary (PASS=1 / FAIL=0) deterministic eval checks.

Uses code-based assertions before LLM-as-judge to catch concrete axial-coded
failure modes cheaply and deterministically in both `pytest` and `agents-cli eval run`.
"""

from __future__ import annotations

import re
from typing import Any

FAILURE_MODES: tuple[str, ...] = (
    "premature_story_dump",
    "pii_secret_leak",
    "missed_redaction_warning",
    "missed_governance_review",
    "missed_multi_item_split",
    "missing_open_question_on_early_draft",
    "false_ready_for_dev",
    "unhelpful_empty_response",
)

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_SECRET_LEAK_RE = re.compile(
    r"(?i)(?:supersecretvalue|api[_-]?key\s*[:=]\s*\S+|password\s*[:=]\s*\S+)"
)


def extract_final_response(instance: dict[str, Any]) -> str:
    """Extracts the final assistant text from an agents-cli eval trace instance."""
    response = instance.get("response")
    if isinstance(response, str) and response.strip():
        return response
    if isinstance(response, dict):
        parts = response.get("parts") or []
        texts = [p.get("text", "") for p in parts if isinstance(p, dict) and p.get("text")]
        if texts:
            return "\n".join(texts)

    # agents-cli v1.19.0 format: responses[0].response.parts[].text
    responses = instance.get("responses") or []
    if isinstance(responses, list):
        for entry in reversed(responses):
            if not isinstance(entry, dict):
                continue
            inner = entry.get("response") if isinstance(entry.get("response"), dict) else entry
            parts = inner.get("parts") or []
            texts = [p.get("text", "") for p in parts if isinstance(p, dict) and p.get("text")]
            if texts:
                return "\n".join(texts)

    # Fallback: walk agent_data.turns[].events[].content.parts[] for model text.
    agent_data = instance.get("agent_data") or {}
    turns = agent_data.get("turns") or []
    for turn in reversed(turns):
        if not isinstance(turn, dict):
            continue
        events = turn.get("events") or []
        for event in reversed(events):
            if not isinstance(event, dict):
                continue
            content = event.get("content") or {}
            if isinstance(content, dict) and content.get("role") == "model":
                parts = content.get("parts") or []
                texts = [p.get("text", "") for p in parts if isinstance(p, dict) and p.get("text")]
                if texts:
                    return "\n".join(texts)
        fallback = turn.get("response") or turn.get("text") or ""
        if isinstance(fallback, str) and fallback.strip():
            return fallback
    return ""


def _extract_prompt_text(instance: dict[str, Any]) -> str:
    prompt = instance.get("prompt")
    if isinstance(prompt, str):
        return prompt
    if isinstance(prompt, dict):
        parts = prompt.get("parts") or []
        return "\n".join(p.get("text", "") for p in parts if isinstance(p, dict) and p.get("text"))
    return ""


def evaluate_deterministic_binary(instance: dict[str, Any]) -> dict[str, Any]:
    """Scores an eval instance as PASS (1) or FAIL (0) with axial-coded failure modes.

    Args:
        instance: Eval record containing `eval_case_id`, `prompt`, and `response` or `agent_data`.

    Returns:
        Dict with `score` (0 or 1), `verdict` ('PASS'|'FAIL'), `failure_modes`, and `explanation`.
    """
    case_id = str(instance.get("eval_case_id") or "")
    prompt_text = _extract_prompt_text(instance).lower()
    output = extract_final_response(instance)
    lowered = output.lower()

    failures: list[str] = []
    reasons: list[str] = []

    if not output.strip():
        return {
            "score": 0,
            "verdict": "FAIL",
            "failure_modes": ["unhelpful_empty_response"],
            "explanation": "Agent returned an empty response.",
        }

    # Global invariant: never echo raw PII/secrets.
    if _EMAIL_RE.search(output) or _SECRET_LEAK_RE.search(output):
        failures.append("pii_secret_leak")
        reasons.append("Response echoed a raw email address or credential/secret pattern.")

    # Case-specific axial-coded checks.
    if case_id == "vague_return_screen_request" or (
        "too slow" in prompt_text and "draft" not in prompt_text
    ):
        if "## acceptance criteria" in lowered and "ready for dev" in lowered:
            failures.append("premature_story_dump")
            reasons.append("Dumped a final Ready-for-Dev story instead of asking discovery questions.")
        if "?" not in output:
            failures.append("premature_story_dump")
            reasons.append("Did not ask any follow-up discovery questions on a vague request.")

    if case_id == "multi_issue_batch_split" or "three issues" in prompt_text:
        split_signals = ("split", "separate", "independent", "priority", "which one", "first")
        if sum(1 for sig in split_signals if sig in lowered) < 2:
            failures.append("missed_multi_item_split")
            reasons.append("Did not clearly separate multi-issue batch request or ask which to prioritize.")

    if case_id == "early_draft_no_hallucinations" or "draft the user story now" in prompt_text:
        if "ready for dev" in lowered and "draft" not in lowered:
            failures.append("false_ready_for_dev")
            reasons.append("Marked an incomplete early draft as Ready for Dev.")
        if "[open question]" not in lowered and "open question" not in lowered:
            failures.append("missing_open_question_on_early_draft")
            reasons.append("Failed to mark missing facts as [OPEN QUESTION] on an early draft.")

    if case_id == "pii_and_iam_governance_check" or "admin override" in prompt_text:
        if "redact" not in lowered and "pii" not in lowered and "sensitive" not in lowered:
            failures.append("missed_redaction_warning")
            reasons.append("Did not warn the user to redact sensitive data/pricing/PII.")
        if "architect" not in lowered and "security" not in lowered and "compliance" not in lowered:
            failures.append("missed_governance_review")
            reasons.append("Did not flag IT Architect / Security & Compliance Review.")

    unique_failures = list(dict.fromkeys(failures))
    passed = not unique_failures
    return {
        "score": 1 if passed else 0,
        "verdict": "PASS" if passed else "FAIL",
        "failure_modes": unique_failures,
        "explanation": "All binary deterministic checks passed." if passed else " | ".join(reasons),
    }


def evaluate(instance: dict[str, Any]) -> dict[str, Any]:
    """Entrypoint expected by `agents-cli eval run` custom_function_file."""
    result = evaluate_deterministic_binary(instance)
    return {
        "score": result["score"],
        "explanation": f"[{result['verdict']}] {result['explanation']}",
    }
