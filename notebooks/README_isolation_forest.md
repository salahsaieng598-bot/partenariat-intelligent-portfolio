# Isolation Forest Shadow Training Notebook

## Scope

`isolation_forest_shadow_training.ipynb` is a Google Colab research notebook
for **submission anomaly detection**. One model row represents a complete
triplet:

`candidate enterprise profile + target offer + submitted dossier`

The notebook:

1. loads and cleans the project's profile snapshot;
2. selects the 90 staged synthetic profiles as generation templates;
3. generates 80 synthetic offers and 1,000 synthetic submissions;
4. injects 10% documented anomaly patterns;
5. trains `sklearn.ensemble.IsolationForest` without labels;
6. calibrates its raw score with Platt scaling on separate groups;
7. explains each shadow-flagged test case with `shap.TreeExplainer`;
8. selects one global shadow threshold on the aggregate calibration set;
9. reports per-family diagnostics at that same threshold without tuning them;
10. evaluates on candidate and offer groups absent from train and calibration;
11. exports a reloadable artifact and a transparent report.

It does **not** modify the platform runtime. It detects statistical anomalies,
not proven fraud, and it must not be used for automatic rejection.

## Explicit synthetic assumption

The default ratio of 1,000 submissions to 80 offers is an arbitrary research
choice made to create a usable synthetic benchmark. It is not calibrated from
platform traffic or from the Moroccan B2B market.

At the design audit, the local platform held 27 offers and only 8 submissions
across 6 offers and 4 applicants. Those records are insufficient for empirical
training and are not used as labelled examples.

## Reference-data boundary and cleaning

Use:

`data/matching/gnn/artifacts/profiles_snapshot.json`

The snapshot currently contains 94 projected profiles. The notebook identifies
and uses exactly the 90 staged synthetic profiles as templates. Account-owner
profiles are excluded from generation.

Certification values are canonicalized before the templates are selected or
any synthetic record is generated. Labels contaminated by confidentiality text
are removed, and `aucune`-style values become empty certification lists. An
assertion prevents confidentiality text from entering generated features.

## Leakage-free split

The notebook applies a three-way, double-group holdout:

- candidate enterprise IDs are disjoint between train, calibration and test,
  with sector-preserving allocation;
- offer IDs are independently disjoint between the three splits;
- candidate-offer pairs are consequently disjoint as well;
- TF-IDF, imputation values, size statistics, scaling and Isolation Forest are
  fit on train only;
- Platt scaling and one global threshold use calibration only;
- test stays untouched until final evaluation.

The exported report records all pairwise overlap counts, which must be zero.

With the default 1,000 rows and 80 offers, the split contains 550 train rows,
150 calibration rows and 300 test rows. Each synthetic anomaly family has 11,
3 and 6 examples respectively. The 15 calibration anomalies aggregated across
families support one global shadow threshold. Three examples per family are
insufficient for reliable family-specific threshold calibration.

## Calibrated score, SHAP and family diagnostics

The raw Isolation Forest score is converted with sklearn logistic regression
(Platt scaling) into a displayable probability. Its precise interpretation is:

`probability of belonging to a synthetic anomaly under the assumed 10% prevalence`

It is not a probability of fraud. The artifact persists both the raw-score
standardizer and the logistic calibrator.

For every test dossier flagged by the single calibrated global threshold,
`shap.TreeExplainer` exports the three strongest local factors. Each factor has
a stable identifier, a French label, its observed value, a signed contribution
and the direction `augmente` or `reduit` the anomaly signal. SHAP explains the
tree output, not the post-hoc Platt probability.

The notebook derives one global probability threshold by maximizing F1 on the
complete calibration Precision-Recall curve (150 rows, 15 anomalies). Every
anomaly family is then inspected using this same threshold. No family-specific
threshold is estimated. Its per-family F1 remains exploratory because each
family contains only three calibration and six test examples.

## Features and anomaly families

The 20 numerical features cover:

- profile structure and completeness;
- budget and motivation quality;
- required-document and stored-evidence coverage;
- sector, zone, certification and partnership-type coherence.

Injected anomaly families:

- profile structure inconsistency;
- subtle budget outlier;
- declaration/evidence mismatch;
- offer/candidate mismatch;
- low-information dossier.

Impossible values such as negative revenue are deliberately excluded. They
belong to deterministic input validation, not statistical anomaly detection.

## Run in Google Colab

1. Open `isolation_forest_shadow_training.ipynb` in Colab.
2. Run all cells with the standard CPU runtime.
3. Upload `profiles_snapshot.json` when prompted.
4. Download the generated files:
   - `dataset_submission_anomaly_training.json`
   - `isolation_forest_submission_v2.pkl`
   - `submission_anomaly_training_report.json`
   - `submission_anomaly_case_explanations.json`
   - `submission_anomaly_methodology_summary.txt`

## Rebuild the notebook

The reviewable source is the percent-format Python file. Rebuild the `.ipynb`
after edits with:

```powershell
.\.venv\Scripts\python.exe notebooks\build_isolation_forest_notebook.py
```

## Local reproducibility check

From the repository root:

```powershell
$env:ANOMALY_REFERENCE_PATH="data/matching/gnn/artifacts/profiles_snapshot.json"
$env:ANOMALY_OUTPUT_DIR="tmp/anomaly-submission-validation"
.\.venv\Scripts\python.exe notebooks\isolation_forest_shadow_training.py
```

Optional environment variables:

- `ANOMALY_SEED`, default `42`;
- `ANOMALY_DATASET_SIZE`, default `1000`, minimum `500`;
- `ANOMALY_OFFER_COUNT`, default `80`, accepted range `60..100`;
- `ANOMALY_FRACTION`, default `0.10`;
- `ANOMALY_CALIBRATION_FRACTION`, default `0.15`;
- `ANOMALY_TEST_FRACTION`, default `0.30`.

## Evaluation and limits

The report includes ROC-AUC, PR-AUC, precision, recall, F1, confusion matrix,
recall by injected anomaly type, false-positive rate by sector, Brier score,
log-loss, ECE, a calibration curve, the calibrated score of every test case,
SHAP factors for every flagged case, one global threshold and per-family
diagnostics evaluated at that threshold.

Reference local run (`seed=42`, 1,000 submissions, 80 offers):

| Metric | Value |
|---|---:|
| ROC-AUC | 0.9637 |
| PR-AUC | 0.7242 |
| Global probability threshold | 32.95% |
| Precision at global threshold | 0.6410 |
| Recall at global threshold | 0.8333 |
| F1 at global threshold | 0.7246 |
| Brier score | 0.0468 |
| ECE (10 bins) | 0.0557 |

Recall by injected family was 0.33 for profile structure, 0.83 for subtle
budget outliers, and 1.00 for declaration/evidence mismatch,
offer/candidate mismatch and low-information dossiers. These results use a new
three-way split and must not be compared directly with the previous two-way
experiment as if they measured a model-only improvement.

Earlier `F1=0` values for budget and low-information dossiers came from
overfitted family-specific thresholds, not from a score regression. Those
thresholds have been removed. At the single global threshold, their test recall
is respectively 0.83 and 1.00. Their per-family F1 remains a preliminary
diagnostic, never a production criterion.

The global ROC-AUC, PR-AUC, F1 and calibration quality are evaluated on the
complete held-out test set (300 rows, 30 anomalies). They are therefore more
stable within this synthetic benchmark than family-level diagnostics. Platt
itself is fitted on 150 calibration rows with 15 aggregate anomalies, so the
result still needs real-world external validation before production use.

These metrics measure recovery of designed synthetic patterns only. Future
runtime integration must remain shadow-only until a real, independently
reviewed and privacy-compliant candidature dataset is available.

## Runtime shadow integration

The dialogue service can score newly submitted candidatures with the exported
artifact while keeping deterministic completeness/risk screening unchanged:

```powershell
$env:SUBMISSION_ANOMALY_MODE="shadow"
$env:SUBMISSION_ANOMALY_ARTIFACT_PATH="isolation_forest_outputs/isolation_forest_submission_v2.pkl"
```

The result is persisted inside the submission payload as `anomaly_shadow` and
contains the calibrated synthetic-anomaly score, the single global threshold,
the shadow flag and the three leading SHAP factors for flagged dossiers. It is
displayed only as decision-support information. It cannot update a submission
status, change the deterministic `risk_score`, accept or reject a candidate.

If the feature flag is off, the artifact is missing, or inference fails, the
submission workflow continues normally with a neutral `disabled` or
`unavailable` shadow status.
