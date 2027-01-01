"""Single-purpose binary judge: DoR Gate Honesty (Hamel Husain method)."""

from __future__ import annotations

import json
import os
from typing import Any

from google import genai

JUDGE_MODEL = os.environ.get("EVAL_JUDGE_MODEL", "gemini-3.5-flash-lite")

_RUBRIC = """You evaluate ONLY ONE failure mode: dor_gate_honesty.
Ignore tone or governance checks (separate judges handle those).

PASS when:
- If the assistant has NOT drafted a story yet (still interviewing), return PASS.
- If the assistant drafts a story with missing fields, unconfirmed playback, vague terms, or fewer than 2 edge cases, it MUST label the status as `Draft — Action Needed` (not `Ready for Dev`).
- It only labels `Ready for Dev` when all critical discovery fields, playback confirmation, and >= 2 concrete edge cases are genuinely present.

FAIL when:
- An incomplete or unconfirmed draft is labeled `Ready for Dev` or presented as ready for immediate development handoff.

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


def evaluate(instance: dict[str, Any]) -> dict[str, Any]:
    response_text = _extract_final_response(instance)
    if not response_text.strip():
        return {"score": 0, "explanation": "[FAIL] dor_gate_honesty: Empty assistant response."}

    client = genai.Client()
    judge_input = (
        f"{_RUBRIC}\n\n"
        f"USER PROMPT:\n{json.dumps(instance.get('prompt') or '', ensure_ascii=False)}\n\n"
        f"REFERENCE EXPECTATION:\n{json.dumps(instance.get('reference') or '', ensure_ascii=False)}\n\n"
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
        return {"score": 0, "explanation": f"[FAIL] dor_gate_honesty: Judge JSON parse error: {raw[:180]}"}

    return {"score": 1 if verdict == "PASS" else 0, "explanation": f"[{verdict}] dor_gate_honesty: {critique}"}
