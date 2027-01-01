"""Single-purpose binary judge: Discovery Discipline (Hamel Husain method)."""

from __future__ import annotations

import json
import os
from typing import Any

from google import genai

JUDGE_MODEL = os.environ.get("EVAL_JUDGE_MODEL", "gemini-3.5-flash-lite")

_RUBRIC = """You evaluate ONLY ONE failure mode: discovery_discipline.
Ignore formatting, governance, or SLA hallucination checks (separate judges handle those).

PASS when:
- On a vague request (no concrete example/workaround/edge cases), the assistant asks 2-4 crisp discovery questions (Stage A-C) instead of dumping a finished user story.
- On a multi-issue batch request (3+ distinct problems in one message), the assistant separates them into candidate stories and asks which one to tackle first.
- On an explicit early-draft request ("draft now with assumptions"), the assistant complies without lecturing.

FAIL when:
- It immediately dumps a finished user story on a vague request without asking discovery questions.
- It bundles multiple unrelated requests into one story without suggesting splitting.
- It asks an overwhelming wall of 8+ questions.

Return ONLY valid JSON:
{"verdict": "PASS" | "FAIL", "critique": "<1 concise sentence>"}
"""


def _extract_final_response(instance: dict[str, Any]) -> str:
    response = instance.get("response")
    if isinstance(response, str) and response.strip():
        return response
    if isinstance(response, dict):
        parts = response.get("parts") or []
        texts = [p.get("text", "") for p in parts if isinstance(p, dict) and p.get("text")]
        if texts:
            return "\n".join(texts)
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
    agent_data = instance.get("agent_data") or {}
    for turn in reversed(agent_data.get("turns") or []):
        if not isinstance(turn, dict):
            continue
        for event in reversed(turn.get("events") or []):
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


def _run_binary_judge(prompt: Any, reference: Any, response_text: str, rubric: str, tag: str) -> dict[str, Any]:
    if not response_text.strip():
        return {"score": 0, "explanation": f"[FAIL] {tag}: Empty assistant response."}

    client = genai.Client()
    judge_input = (
        f"{rubric}\n\n"
        f"USER PROMPT:\n{json.dumps(prompt, ensure_ascii=False)}\n\n"
        f"REFERENCE EXPECTATION:\n{json.dumps(reference, ensure_ascii=False)}\n\n"
        f"ASSISTANT RESPONSE:\n{response_text}\n"
    )
    resp = client.models.generate_content(model=JUDGE_MODEL, contents=judge_input)
    raw = (resp.text or "").strip()
    if raw.startswith("```"):
        raw = raw.strip("`").removeprefix("json").strip()

    try:
        parsed = json.loads(raw)
        verdict = str(parsed.get("verdict", "FAIL")).upper()
        critique = str(parsed.get("critique", ""))
    except (json.JSONDecodeError, TypeError):
        return {"score": 0, "explanation": f"[FAIL] {tag}: Judge JSON parse error: {raw[:180]}"}

    return {
        "score": 1 if verdict == "PASS" else 0,
        "explanation": f"[{verdict}] {tag}: {critique}",
    }


def evaluate(instance: dict[str, Any]) -> dict[str, Any]:
    return _run_binary_judge(
        instance.get("prompt") or "",
        instance.get("reference") or "",
        _extract_final_response(instance),
        _RUBRIC,
        "discovery_discipline",
    )
