# Heart model evaluation engineering roadmap

[Application and setup](README.md)

## Current scope

`train.py` deduplicates and splits the source data. The hosted API serves only 19 aggregate confusion matrices and split sizes for a 61-example holdout. It cannot issue an individual prediction.

The phases below are planned. Each exit check must pass before the next phase. Performance thresholds are proposed release criteria.

## Phase 1 · Immediate hardening and technical debt

**Make evaluation failures explicit**

- [x] Extend `evaluation/prepare_release.py` with invariants across thresholds. Class totals must remain constant, predicted positives must never increase as the threshold rises and each matrix must sum to the holdout size.
- [x] `evaluation/main.py` uses SQL nulls for undefined ratios. Add an explicit unavailable state in the client, clear stale results on 503 and ensure a slow earlier response cannot overwrite a newer slider value.

**Exit check** — Extend `evaluation/test_evaluation.py` with an empty predicted-positive set, damaged split metadata, invalid step size and out-of-order requests. All 19 valid thresholds must still match offline counts.

**Phase 1 verification** — Checked evaluation totals across thresholds and improved undefined metrics and stale result handling. Export tests, aggregate API checks and mobile Chrome.

## Phase 2 · Production infrastructure and CI/CD

**Keep training and serving separate**

- [x] Use a multi-stage Dockerfile with Python 3.11 training dependencies confined to a protected builder. Copy only the output of `evaluation/prepare_release.py` into the runtime. Add a Docker Compose service with a read-only filesystem and a health probe.
- [x] Run Ruff, `python -m unittest -v test_training` and `python -m unittest discover -s evaluation -v` in GitHub Actions. Check the file allowlist and reject releases containing raw rows, a notebook or a trained checkpoint.

**Exit check** — Preview the prepared directory on Vercel. Verify `/api/health` and thresholds 5, 50 and 95. Confirm an off-grid threshold returns 422. If checks fail retain the prior release with its exact client and database.

**Phase 2 delivery** — See [container release](README.md#container-release) for reproducible checks, deployment gates and rollback.

## Phase 3 · Observability and benchmarking

**Quantify uncertainty and service health**

- [ ] Emit structured status, release ID, threshold bucket and query duration. Track p95 and incomplete-database failures. Keep raw records and per-example scores out of the service and logs.
- [ ] Run repeated stratified evaluation offline with fixed seeds and training-only preprocessing. Report median and range of recall, precision and balanced accuracy. Compare against a documented simple baseline.

**Exit check** — Archive aggregate results and split definitions with each release. Require count parity for the original split and a reproducible second run. Changes to the split must produce a new version label.

## Phase 4 · Advanced feature expansion

**Compare operating points without individual predictions**

- [ ] Once threshold checks pass, let readers compare two operating points in one view. Show absolute changes in false positives and false negatives and the shared denominator.
- [ ] Explain the effect of the small holdout and repeated exploration. Keep the viewer educational. Do not infer a clinical recommendation or introduce patient-level inputs.

**Exit check** — At thresholds 25 and 75, compare every displayed delta with an independent aggregate calculation. Verify keyboard use, a narrow viewport and the undefined-ratio state.
