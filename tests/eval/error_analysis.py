"""Hamel Husain error-analysis & binary judge calibration pipeline.

Supports:
1. Open-coding export (JSONL template for inspecting real traces and writing notes)
2. Axial-coding failure-mode frequency rollup
3. Binary LLM-judge alignment vs. human labels (Agreement, TPR, TNR, Balanced Accuracy, Cohen's Kappa)
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any


def summarize_failure_modes(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregates binary pass rate and axial-coded failure-mode counts."""
    total = len(results)
    if total == 0:
        return {"total": 0, "passed": 0, "failed": 0, "pass_rate": 0.0, "failure_modes": {}}

    passed = sum(1 for item in results if item.get("score") == 1 or item.get("verdict") == "PASS")
    counter: Counter[str] = Counter()
    for item in results:
        for mode in item.get("failure_modes") or []:
            counter[str(mode)] += 1

    return {
        "total": total,
        "passed": passed,
        "failed": total - passed,
        "pass_rate": round(passed / total, 4),
        "failure_modes": dict(counter.most_common()),
    }


def compute_judge_alignment(
    judge_labels: dict[str, int],
    human_labels: dict[str, int],
) -> dict[str, Any]:
    """Computes TPR, TNR, Balanced Accuracy, Agreement, and Cohen's Kappa (1=PASS, 0=FAIL)."""
    shared_ids = sorted(set(judge_labels) & set(human_labels))
    if not shared_ids:
        return {"status": "error", "reason": "no_overlapping_case_ids"}

    tp = fp = tn = fn = 0
    for cid in shared_ids:
        j = 1 if judge_labels[cid] else 0
        h = 1 if human_labels[cid] else 0
        if j == 1 and h == 1:
            tp += 1
        elif j == 1 and h == 0:
            fp += 1
        elif j == 0 and h == 0:
            tn += 1
        else:
            fn += 1

    total = len(shared_ids)
    agreement = (tp + tn) / total
    tpr = tp / (tp + fn) if (tp + fn) else None
    tnr = tn / (tn + fp) if (tn + fp) else None
    balanced_accuracy = (
        (tpr + tnr) / 2 if (tpr is not None and tnr is not None) else None
    )

    # Cohen's kappa: (p_o - p_e) / (1 - p_e)
    p_j_pos = (tp + fp) / total
    p_j_neg = (tn + fn) / total
    p_h_pos = (tp + fn) / total
    p_h_neg = (tn + fp) / total
    p_e = p_j_pos * p_h_pos + p_j_neg * p_h_neg
    kappa = (agreement - p_e) / (1 - p_e) if (1 - p_e) > 0 else None

    return {
        "status": "ok",
        "compared": total,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "agreement": round(agreement, 4),
        "tpr": round(tpr, 4) if tpr is not None else None,
        "tnr": round(tnr, 4) if tnr is not None else None,
        "balanced_accuracy": round(balanced_accuracy, 4) if balanced_accuracy is not None else None,
        "cohens_kappa": round(kappa, 4) if kappa is not None else None,
    }


def export_open_coding_template(results: list[dict[str, Any]], out_path: Path) -> int:
    """Writes a JSONL trace-review sheet for manual open coding -> axial coding."""
    lines: list[str] = []
    for item in results:
        row = {
            "eval_case_id": item.get("eval_case_id", ""),
            "verdict": item.get("verdict", ""),
            "score": item.get("score", ""),
            "open_coding_note": "",
            "axial_failure_mode": "",
            "human_label": None,
        }
        lines.append(json.dumps(row, ensure_ascii=False))
    out_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return len(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Hamel Husain error analysis & judge calibration.")
    parser.add_argument("--results", required=True, help="Path to JSON list of binary eval results.")
    parser.add_argument("--human-labels", help="Optional JSON mapping eval_case_id -> 0|1.")
    parser.add_argument("--export-open-coding", help="Optional JSONL output path for manual trace review.")
    args = parser.parse_args()

    raw_results = json.loads(Path(args.results).read_text(encoding="utf-8"))
    output: dict[str, Any] = {"summary": summarize_failure_modes(raw_results)}

    if args.human_labels:
        human = json.loads(Path(args.human_labels).read_text(encoding="utf-8"))
        judge = {str(r["eval_case_id"]): int(r.get("score", 0)) for r in raw_results if "eval_case_id" in r}
        output["alignment"] = compute_judge_alignment(judge, human)

    if args.export_open_coding:
        count = export_open_coding_template(raw_results, Path(args.export_open_coding))
        output["open_coding_rows_exported"] = count

    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
