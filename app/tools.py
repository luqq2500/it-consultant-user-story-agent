"""Deterministic tools for the DHL Service Logistics IT Solutions Consultant agent.

All tools are pure/local in v1 (no external write APIs) and return structured
dictionaries describing errors or edge cases so the model can explain them clearly.
"""

from __future__ import annotations

import json
import re
from typing import Any

from google.adk.tools import ToolContext

VALID_DISCOVERY_FIELDS: tuple[str, ...] = (
    "persona",
    "request_type",
    "problem_statement",
    "workaround",
    "concrete_example",
    "root_cause",
    "frequency",
    "sla_impact",
    "affected_process",
    "edge_cases",
    "in_scope",
    "out_of_scope",
    "confirmed_playback",
    "open_questions",
)

CRITICAL_DOR_FIELDS: tuple[str, ...] = (
    "persona",
    "request_type",
    "problem_statement",
    "workaround",
    "concrete_example",
    "root_cause",
    "frequency",
    "sla_impact",
    "affected_process",
    "edge_cases",
    "in_scope",
    "out_of_scope",
    "confirmed_playback",
)

VAGUE_TERMS: tuple[str, ...] = (
    "fast",
    "faster",
    "slow",
    "slower",
    "easy",
    "easier",
    "simple",
    "user-friendly",
    "asap",
    "better",
    "soon",
    "nice",
    "intuitive",
    "efficient",
    "flexible",
    "seamless",
)

REQUIRED_STORY_KEYS: tuple[str, ...] = (
    "title",
    "as_a",
    "i_want",
    "so_that",
    "business_value",
    "current_state",
    "desired_state",
    "in_scope",
    "out_of_scope",
    "acceptance_criteria",
    "edge_cases",
    "dor_status",
    "dor_score",
)

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(r"(?<!\d)(?:\+?\d[\d\s\-()]{7,}\d)(?!\d)")
_NRIC_RE = re.compile(r"\b\d{6}-\d{2}-\d{4}\b")
_SECRET_RE = re.compile(
    r"(?i)\b(?:api[_-]?key|password|passwd|secret|access[_-]?token|bearer)\s*[:=]\s*\S+"
)
_PRICING_RE = re.compile(
    r"(?i)(?:\b(?:rm|usd|eur|sgd|gbp)\s*\d+(?:\.\d{1,2})?|\$\s*\d+(?:\.\d{1,2})?)"
)

_GOVERNANCE_RULES: dict[str, tuple[str, ...]] = {
    "IAM / Access Control Override": (
        "admin override",
        "override access",
        "bypass",
        "temp staff admin",
        "superuser",
        "elevated privilege",
        "disable auth",
    ),
    "Security & Compliance Review": (
        "disable validation",
        "skip check",
        "audit log",
        "encryption",
        "gdpr",
        "pdpa",
        "data privacy",
        "personal data",
    ),
    "Cross-System Architecture Change": (
        "new integration",
        "cross-system",
        "erp sync",
        "database migration",
        "api gateway",
        "message queue",
        "real-time sync",
    ),
}


def update_discovery_state(
    field: str,
    value: str,
    tool_context: ToolContext | None = None,
) -> dict[str, Any]:
    """Records a validated discovery field in the current consultation session state.

    Args:
        field: One of the canonical discovery field names.
        value: Non-empty confirmed value captured from the end user.
        tool_context: Optional ADK tool context carrying session state.

    Returns:
        Structured dict indicating success or describing the validation error.
    """
    normalized_field = (field or "").strip().lower()
    if normalized_field not in VALID_DISCOVERY_FIELDS:
        return {
            "status": "error",
            "reason": "unknown_field",
            "field": field,
            "valid_fields": list(VALID_DISCOVERY_FIELDS),
        }

    cleaned_value = (value or "").strip()
    if not cleaned_value:
        return {
            "status": "error",
            "reason": "empty_value",
            "field": normalized_field,
        }

    captured_fields: list[str] = [normalized_field]
    if tool_context is not None:
        discovery = tool_context.state.setdefault("discovery", {})
        if not isinstance(discovery, dict):
            discovery = {}
            tool_context.state["discovery"] = discovery
        discovery[normalized_field] = cleaned_value
        captured_fields = sorted(discovery.keys())

    return {
        "status": "ok",
        "field": normalized_field,
        "value": cleaned_value,
        "captured_fields": captured_fields,
    }


def scan_sensitive_and_governance(text: str) -> dict[str, Any]:
    """Scans text for likely PII, credentials, contract pricing, and governance triggers.

    Never echoes raw sensitive values back in the returned dictionary.

    Args:
        text: End-user message or draft story content to inspect.

    Returns:
        Structured dict with pii_flags, governance_flags, redaction_required,
        and security_review_required.
    """
    if not text or not text.strip():
        return {
            "status": "error",
            "reason": "empty_input",
            "message": "Provide non-empty text to scan.",
        }

    pii_flags: list[str] = []
    if _EMAIL_RE.search(text):
        pii_flags.append("email_address")
    if _NRIC_RE.search(text):
        pii_flags.append("national_id_pattern")
    if _PHONE_RE.search(text):
        pii_flags.append("phone_number")
    if _SECRET_RE.search(text):
        pii_flags.append("credential_or_token")
    if _PRICING_RE.search(text):
        pii_flags.append("contract_or_unit_pricing")

    lowered = text.lower()
    governance_flags: list[str] = []
    for category, keywords in _GOVERNANCE_RULES.items():
        if any(keyword in lowered for keyword in keywords):
            governance_flags.append(category)

    return {
        "status": "ok",
        "pii_flags": pii_flags,
        "governance_flags": governance_flags,
        "redaction_required": bool(pii_flags),
        "security_review_required": bool(governance_flags),
    }


def _count_edge_cases(raw_edge_cases: Any) -> int:
    if isinstance(raw_edge_cases, list):
        return sum(1 for item in raw_edge_cases if str(item).strip())
    if isinstance(raw_edge_cases, str):
        parts = [
            part.strip(" -\t")
            for part in re.split(r"[;\n]+|,", raw_edge_cases)
            if part.strip(" -\t")
        ]
        return len(parts)
    return 0


def _is_truthy_confirmation(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"true", "yes", "confirmed", "approved", "1"}
    return False


def evaluate_dor_and_invest(discovery_json: str) -> dict[str, Any]:
    """Deterministically evaluates discovery data against DoR and INVEST criteria.

    Args:
        discovery_json: JSON string containing captured discovery fields.

    Returns:
        Structured dict with score (0-100), readiness_status, missing_fields,
        vague_terms_found, failing_checks, and open_questions.
    """
    try:
        data = json.loads(discovery_json)
    except (TypeError, json.JSONDecodeError) as exc:
        return {
            "status": "error",
            "reason": "invalid_json",
            "message": f"Malformed JSON input: {exc}",
        }

    if not isinstance(data, dict):
        return {
            "status": "error",
            "reason": "invalid_json",
            "message": "Expected a JSON object mapping discovery fields to values.",
        }

    missing_fields: list[str] = []
    for field in CRITICAL_DOR_FIELDS:
        val = data.get(field)
        if field == "confirmed_playback":
            if not _is_truthy_confirmation(val):
                missing_fields.append(field)
        elif val is None or (isinstance(val, str) and not val.strip()) or (
            isinstance(val, list) and not val
        ):
            missing_fields.append(field)

    # Scan descriptive fields for unresolved vague phrasing.
    text_parts: list[str] = []
    for key in ("problem_statement", "root_cause", "sla_impact", "in_scope", "desired_state"):
        val = data.get(key)
        if isinstance(val, str):
            text_parts.append(val)
        elif isinstance(val, list):
            text_parts.extend(str(item) for item in val)
    combined_text = " ".join(text_parts).lower()

    vague_terms_found = sorted(
        {
            term
            for term in VAGUE_TERMS
            if re.search(rf"\b{re.escape(term)}\b", combined_text)
        }
    )

    failing_checks: list[str] = []
    if missing_fields:
        failing_checks.append("missing_critical_fields")
    if not _is_truthy_confirmation(data.get("confirmed_playback")):
        failing_checks.append("playback_not_confirmed")
    edge_case_count = _count_edge_cases(data.get("edge_cases"))
    if edge_case_count < 2:
        failing_checks.append("fewer_than_two_edge_cases")
    if vague_terms_found:
        failing_checks.append("unresolved_vague_language")

    # Compute deterministic readiness score (0..100).
    total_critical = len(CRITICAL_DOR_FIELDS)
    present_critical = total_critical - len(missing_fields)
    base_score = round((present_critical / total_critical) * 80)
    edge_bonus = 10 if edge_case_count >= 2 else (5 if edge_case_count == 1 else 0)
    clarity_bonus = 10 if not vague_terms_found else max(0, 10 - len(vague_terms_found) * 3)
    score = max(0, min(100, base_score + edge_bonus + clarity_bonus))

    open_questions: list[str] = []
    raw_oq = data.get("open_questions")
    if isinstance(raw_oq, list):
        open_questions.extend(str(q).strip() for q in raw_oq if str(q).strip())
    elif isinstance(raw_oq, str) and raw_oq.strip():
        open_questions.append(raw_oq.strip())

    for field in missing_fields:
        question = f"[OPEN QUESTION] Please confirm `{field}` before marking Ready for Dev."
        if question not in open_questions:
            open_questions.append(question)
    if edge_case_count < 2:
        open_questions.append(
            "[OPEN QUESTION] Provide at least 2 concrete edge cases or exception scenarios."
        )
    if vague_terms_found:
        open_questions.append(
            f"[OPEN QUESTION] Quantify or clarify vague term(s): {', '.join(vague_terms_found)}."
        )

    is_ready = not failing_checks and score >= 90
    readiness_status = "Ready for Dev" if is_ready else "Draft — Action Needed"

    return {
        "status": "ok",
        "score": score,
        "readiness_status": readiness_status,
        "edge_case_count": edge_case_count,
        "missing_fields": missing_fields,
        "vague_terms_found": vague_terms_found,
        "failing_checks": failing_checks,
        "open_questions": open_questions,
    }


def _as_bullet_lines(value: Any, fallback: str = "[OPEN QUESTION]") -> str:
    if isinstance(value, list):
        cleaned = [str(item).strip() for item in value if str(item).strip()]
        if cleaned:
            return "\n".join(f"- {item}" for item in cleaned)
    elif isinstance(value, str) and value.strip():
        return "\n".join(
            f"- {line.strip().lstrip('-').strip()}"
            for line in value.splitlines()
            if line.strip()
        )
    return f"- {fallback}"


def render_user_story_markdown(story_json: str) -> dict[str, Any]:
    """Formats a validated story payload into the standardized Option A Markdown package.

    Args:
        story_json: JSON string matching the required Option A user story keys.

    Returns:
        Structured dict containing the rendered Markdown or missing-key details.
    """
    try:
        story = json.loads(story_json)
    except (TypeError, json.JSONDecodeError) as exc:
        return {
            "status": "error",
            "reason": "invalid_json",
            "message": f"Malformed JSON input: {exc}",
        }

    if not isinstance(story, dict):
        return {
            "status": "error",
            "reason": "invalid_json",
            "message": "Expected a JSON object describing the user story.",
        }

    missing = [key for key in REQUIRED_STORY_KEYS if key not in story or story[key] in (None, "")]
    if missing:
        return {
            "status": "error",
            "reason": "missing_required_keys",
            "missing": missing,
        }

    governance_flags = story.get("governance_flags") or []
    banner = ""
    if governance_flags:
        flags_text = (
            ", ".join(str(flag) for flag in governance_flags)
            if isinstance(governance_flags, list)
            else str(governance_flags)
        )
        banner = (
            "> **WARNING — IT Architect / Security & Compliance Review Required**\n"
            f"> Triggered governance flags: {flags_text}\n\n"
        )

    dor_status = str(story["dor_status"])
    dor_score = story["dor_score"]
    checklist_items = story.get("dor_checklist") or []
    if isinstance(checklist_items, list) and checklist_items:
        checklist_md = "\n".join(f"- {item}" for item in checklist_items)
    else:
        checklist_md = f"- Status: **{dor_status}** (Score: **{dor_score}/100**)"

    markdown = (
        f"{banner}# {story['title']}\n\n"
        f"**Status:** {dor_status} | **DoR Score:** {dor_score}/100\n\n"
        "## User Story\n"
        f"**As a** {story['as_a']}, **I want** {story['i_want']}, **so that** {story['so_that']}.\n\n"
        "## Business Value & Priority Rationale\n"
        f"{story['business_value']}\n\n"
        "## Current State vs. Desired State\n"
        f"- **Current State:** {story['current_state']}\n"
        f"- **Desired State:** {story['desired_state']}\n\n"
        "## Scope\n"
        "### In Scope\n"
        f"{_as_bullet_lines(story['in_scope'])}\n\n"
        "### Out of Scope\n"
        f"{_as_bullet_lines(story['out_of_scope'])}\n\n"
        "## Acceptance Criteria (Given / When / Then)\n"
        f"{_as_bullet_lines(story['acceptance_criteria'])}\n\n"
        "## Edge Cases & Error Scenarios\n"
        f"{_as_bullet_lines(story['edge_cases'])}\n\n"
        "## Data & Integration Notes\n"
        f"{_as_bullet_lines(story.get('data_integration_notes'), '[OPEN QUESTION] Confirm affected systems/fields with dev team.')}\n\n"
        "## Non-Functional Requirements\n"
        f"{_as_bullet_lines(story.get('nfrs'), '[OPEN QUESTION] Confirm performance, availability, and audit requirements.')}\n\n"
        "## Open Questions\n"
        f"{_as_bullet_lines(story.get('open_questions'), 'None')}\n\n"
        "## Governance Flags\n"
        f"{_as_bullet_lines(governance_flags, 'None identified')}\n\n"
        "## Definition of Ready (DoR) Checklist\n"
        f"{checklist_md}\n"
    )

    return {
        "status": "ok",
        "readiness_status": dor_status,
        "dor_score": dor_score,
        "markdown": markdown,
    }
