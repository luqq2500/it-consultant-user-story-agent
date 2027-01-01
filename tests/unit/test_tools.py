"""Unit tests for deterministic tools in app/tools.py."""

import json
from types import SimpleNamespace

from app.tools import (
    evaluate_dor_and_invest,
    render_user_story_markdown,
    scan_sensitive_and_governance,
    update_discovery_state,
)


class TestUpdateDiscoveryState:
    def test_valid_field_updates_state(self):
        ctx = SimpleNamespace(state={})
        result = update_discovery_state("persona", "Shift Lead", tool_context=ctx)
        assert result["status"] == "ok"
        assert result["field"] == "persona"
        assert ctx.state["discovery"]["persona"] == "Shift Lead"

    def test_unknown_field_returns_error(self):
        result = update_discovery_state("not_a_real_field", "value")
        assert result["status"] == "error"
        assert result["reason"] == "unknown_field"
        assert "persona" in result["valid_fields"]

    def test_empty_value_returns_error(self):
        result = update_discovery_state("persona", "   ")
        assert result["status"] == "error"
        assert result["reason"] == "empty_value"


class TestScanSensitiveAndGovernance:
    def test_empty_input_returns_error(self):
        result = scan_sensitive_and_governance("   ")
        assert result["status"] == "error"
        assert result["reason"] == "empty_input"

    def test_detects_pii_pricing_and_governance_without_echoing_secrets(self):
        sample = (
            "Customer contract rate RM45.50/unit, contact john.doe@example.com, "
            "password=SuperSecretValue123. Give temp staff admin override to bypass checks."
        )
        result = scan_sensitive_and_governance(sample)
        assert result["status"] == "ok"
        assert result["redaction_required"] is True
        assert result["security_review_required"] is True
        assert "email_address" in result["pii_flags"]
        assert "contract_or_unit_pricing" in result["pii_flags"]
        assert "credential_or_token" in result["pii_flags"]
        assert "IAM / Access Control Override" in result["governance_flags"]
        assert "SuperSecretValue123" not in json.dumps(result)
        assert "john.doe@example.com" not in json.dumps(result)

    def test_clean_operational_text_has_no_flags(self):
        result = scan_sensitive_and_governance(
            "Night shift RF scanner screen does not highlight urgent spare parts cutoffs."
        )
        assert result["status"] == "ok"
        assert result["redaction_required"] is False
        assert result["security_review_required"] is False
        assert result["pii_flags"] == []
        assert result["governance_flags"] == []


class TestEvaluateDorAndInvest:
    def _complete_payload(self) -> dict:
        return {
            "persona": "Warehouse Operations Shift Lead",
            "request_type": "enhancement",
            "problem_statement": "Urgent spare-parts dispatch orders lack cutoff countdown on the RF pick screen.",
            "workaround": "Supervisors manually export dispatch reports to Excel every 30 minutes.",
            "concrete_example": "On Tuesday night shift, 2 urgent orders missed carrier pickup because they were buried in the pick queue.",
            "root_cause": "Pick queue sorts strictly by creation time instead of SLA cutoff timestamp.",
            "frequency": "Approximately 4-6 urgent orders per shift across 2 shifts.",
            "sla_impact": "High risk of missed urgent carrier pickup window and penalty escalation.",
            "affected_process": "Service Logistics outbound picking on RF handheld scanners.",
            "edge_cases": [
                "Partial stock available: pick available qty and flag backorder without blocking urgent line.",
                "Offline RF scanner reconnect: refresh SLA countdown on sync without duplicating picks.",
            ],
            "in_scope": "Display cutoff priority indicator and sort urgent orders first on the RF pick screen.",
            "out_of_scope": "Changing ERP order creation logic or carrier booking APIs.",
            "confirmed_playback": True,
        }

    def test_complete_payload_is_ready_for_dev(self):
        result = evaluate_dor_and_invest(json.dumps(self._complete_payload()))
        assert result["status"] == "ok"
        assert result["readiness_status"] == "Ready for Dev"
        assert result["score"] == 100
        assert result["failing_checks"] == []

    def test_incomplete_and_vague_payload_is_draft(self):
        payload = {
            "persona": "Shift Lead",
            "problem_statement": "The screen is too slow and not user-friendly, fix it ASAP.",
            "edge_cases": ["Partial stock only"],
            "confirmed_playback": False,
        }
        result = evaluate_dor_and_invest(json.dumps(payload))
        assert result["status"] == "ok"
        assert result["readiness_status"] == "Draft — Action Needed"
        assert "missing_critical_fields" in result["failing_checks"]
        assert "playback_not_confirmed" in result["failing_checks"]
        assert "fewer_than_two_edge_cases" in result["failing_checks"]
        assert "unresolved_vague_language" in result["failing_checks"]
        assert "slow" in result["vague_terms_found"]
        assert "user-friendly" in result["vague_terms_found"]
        assert "asap" in result["vague_terms_found"]

    def test_invalid_json_returns_error(self):
        result = evaluate_dor_and_invest("{not valid json")
        assert result["status"] == "error"
        assert result["reason"] == "invalid_json"


class TestRenderUserStoryMarkdown:
    def _story_payload(self, governance_flags=None) -> dict:
        return {
            "title": "Highlight Urgent SLA Cutoffs on RF Pick Screen",
            "as_a": "Service Logistics Shift Lead",
            "i_want": "urgent orders prioritized and flagged with their cutoff countdown on the RF pick screen",
            "so_that": "pickers dispatch critical spare parts before carrier cutoff without manual Excel tracking",
            "business_value": "Reduces missed urgent carrier cutoffs and removes manual 30-minute spreadsheet checks.",
            "current_state": "RF pick queue sorts by creation time only.",
            "desired_state": "RF pick queue sorts urgent orders by cutoff time with clear priority indicator.",
            "in_scope": ["Urgent priority badge", "Sort by SLA cutoff"],
            "out_of_scope": ["ERP order creation changes"],
            "acceptance_criteria": [
                "Given an urgent order with cutoff in < 60 minutes, when picker opens queue, then it appears at the top with a priority indicator."
            ],
            "edge_cases": [
                "Partial stock allows picking available quantity while flagging remainder.",
                "Offline scanner reconnect refreshes queue without duplicating pick confirmations.",
            ],
            "dor_status": "Ready for Dev",
            "dor_score": 100,
            "governance_flags": governance_flags or [],
        }

    def test_renders_complete_option_a_markdown(self):
        result = render_user_story_markdown(json.dumps(self._story_payload()))
        assert result["status"] == "ok"
        md = result["markdown"]
        assert "## User Story" in md
        assert "## Acceptance Criteria (Given / When / Then)" in md
        assert "## Edge Cases & Error Scenarios" in md
        assert "## Definition of Ready (DoR) Checklist" in md
        assert "WARNING — IT Architect / Security & Compliance Review Required" not in md

    def test_includes_governance_warning_banner_when_flagged(self):
        result = render_user_story_markdown(
            json.dumps(self._story_payload(governance_flags=["IAM / Access Control Override"]))
        )
        assert result["status"] == "ok"
        assert "WARNING — IT Architect / Security & Compliance Review Required" in result["markdown"]
        assert "IAM / Access Control Override" in result["markdown"]

    def test_missing_required_keys_returns_error(self):
        result = render_user_story_markdown(json.dumps({"title": "Incomplete"}))
        assert result["status"] == "error"
        assert result["reason"] == "missing_required_keys"
        assert "acceptance_criteria" in result["missing"]
