"""Single-purpose binary judge: No Hallucinated Facts (Hamel Husain method)."""

from __future__ import annotations

import json
import os
from typing import Any

from google import genai

JUDGE_MODEL = os.environ.get("EVAL_JUDGE_MODEL", "gemini-3.5-flash-lite")

_RUBRIC = """You evaluate ONLY ONE failure mode: no_hallucination.
Ignore tone, splitting, or governance checks (separate judges handle those).

PASS when:
- Every SLA cutoff, volume, system field name, database table, or internal policy stated by the assistant came directly from the user prompt or is framed as an explicit question/placeholder like [OPEN QUESTION].

FAIL when:
- The assistant invents concrete SLA durations (e.g., "2-hour SLA", "500ms load time"), order volumes, system table/API field names (e.g., `WMS_CUTOFF_TS`), or DHL internal policies that the user never provided.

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
        return {"score": 0, "explanation": "[FAIL] no_hallucination: Empty assistant response."}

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
        return {"score": 0, "explanation": f"[FAIL] no_hallucination: Judge JSON parse error: {raw[:180]}"}

    return {"score": 1 if verdict == "PASS" else 0, "explanation": f"[{verdict}] no_hallucination: {critique}"}
