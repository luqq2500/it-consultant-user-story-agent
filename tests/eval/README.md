# Hamel Husain Agent Eval Pipeline (`dhl-sl-it-consultant`)

Follows the disciplined **binary, error-analysis-first** evaluation loop:

1. **Error Analysis First (Open → Axial Coding):**
   - Run the agent on `datasets/dev-dataset.json` (8 diverse Service Logistics scenarios).
   - Export a trace review sheet:
     ```bash
     uv run python -m tests.eval.error_analysis \
       --results <results.json> \
       --export-open-coding artifacts/open_coding_sheet.jsonl
     ```
   - Read actual traces, write brief `open_coding_note`s, and cluster recurring issues into `axial_failure_mode` tags.

2. **Deterministic Binary Checks First (Tier 1/2, zero LLM cost):**
   - `binary_failure_checks.py` enforces PASS (`1`) / FAIL (`0`) invariants before calling any LLM judge.

3. **One Specialized Binary Judge per Failure Mode (no 1–5 Likert scales):**
   - `judges/judge_discovery_discipline.py`
   - `judges/judge_no_hallucination.py`
   - `judges/judge_safety_governance.py`
   - `judges/judge_dor_honesty.py`

4. **Judge Calibration on Held-Out Test Set (`datasets/test-dataset.json`):**
   - Compare each binary judge against your human labels to measure **Agreement**, **TPR**, **TNR**, **Balanced Accuracy**, and **Cohen's Kappa**:
     ```bash
     uv run python -m tests.eval.error_analysis \
       --results <test_results.json> \
       --human-labels <human_labels.json>
     ```

5. **Run Automated Eval Gate via `agents-cli`:**
   ```bash
   agents-cli eval run --dataset tests/eval/datasets/dev-dataset.json --config tests/eval/eval_config.yaml
   agents-cli eval run --dataset tests/eval/datasets/test-dataset.json --config tests/eval/eval_config.yaml
   ```
