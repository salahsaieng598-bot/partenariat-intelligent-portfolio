# BASS scoring service - feature contract and shadow inference v2.1

This service is the isolated starting point for the proposed BASS layer. The
current implementation builds seven auditable feature evidences and can compute
an isolated expert estimate of partnership fit. It does not claim an empirically
calibrated probability of partnership success.

## Current scope

- Versioned Pydantic contracts for offer, requester, candidate, history, and
  reputation evidence.
- Deterministic calculation and discretization of X1-X7.
- Explicit `UNKNOWN` handling: absent history or reputation is never converted
  to `LOW`.
- Per-feature provenance and evidence status.
- No imports from or modifications to the live C1/C2/C3/RRF runtime.
- Full 2187-column outcome CPTs for the `sous_traitance`, `revendeur`,
  `distributeur`, `integrateur`, and `fournisseur` expert models.
- Exact Bayesian marginalization of missing variables, including `X5 -> X7`.
- Deterministic local sensitivity explanations, explicitly not called SHAP.
- FastAPI endpoint `POST /api/scoring/bass/shadow` and explicit shadow health.
- Separate persistence is owned by Dialogue's `bass_shadow_results` table.
- Matching-page display remains informational: no ranking or decision effect.
- Partnership-specific parameters are versioned expert assumptions. The v2.1
  model records their source and rationale; they are not learned or calibrated
  from real partnership outcomes.

## Deliberate corrections to the mathematical draft

- X2 measures coverage of certifications required by the offer. It does not
  reward arbitrary certification overlap between the requester and candidate.
- X4 uses explicit coordinates first, then a versioned local gazetteer for
  recognized city labels. Distances derived from zones are approximate city-
  centroid Haversine distances with persisted provenance; unresolved labels
  remain `UNKNOWN`.
- X5 uses verified outcomes only. Cold start is `UNKNOWN`.
- X6 consumes a precomputed E5 offer-candidate cosine so this service does not
  reload the embedding model.
- X7 consumes verified reputation evidence only.
- No value is called a calibrated probability of partnership success while no
  labelled real-world outcome dataset exists.
- Additive pre-sigmoid contributions are not labelled SHAP values.

## Inference assumptions

- The expert parameters come from the mathematical draft and are not learned
  from real partnership outcomes.
- X1-X6 use explicit uniform cold-start priors until a representative outcome
  dataset can support estimation.
- `P(X7|X5)` preserves the proposed history-to-reputation dependency.
- Exact enumeration is used instead of adding `pgmpy`; with seven ternary
  variables it evaluates at most 2187 assignments and remains deterministic.
- Missing values are omitted from evidence and marginalized, never mapped to
  `LOW`.
- Variables that do not apply to an offer are separated from missing evidence.
  In particular, X2 is excluded from the UI coverage denominator when the
  offer has no usable certification requirement; it is never forced to `HIGH`.

## Partnership expert models v2.1

| Model | Dominant expert sensitivities | Typical explicit aliases |
|---|---|---|
| `sous_traitance` | delivery fit, certifications, geography, history | sous-traitant technique, sous-traitant industriel |
| `revendeur` | local coverage, history, reputation | revendeur, revendeur agree, revendeur exclusif |
| `distributeur` | capacity/size, territory, history, reputation | distributeur, agree, exclusif, regional |
| `integrateur` | sector/technical fit, semantic fit, certifications | integrateur industriel, logiciel, ERP, MES |
| `fournisseur` | sector fit, compliance, capacity proxy, geography, history | fournisseur industriel, technique, local, agree |

All aliases are normalized and validated for cross-model collisions. The
selected model label, rationale, and parameter source are returned with every
shadow result. Scores remain expert estimates: they are not empirically
calibrated probabilities and should not be compared across partnership families
as if they shared a learned real-world scale.

## Not implemented yet

- Empirical probability calibration or CPT learning from real outcomes.
- True SHAP explanations.
- Production activation, automatic decisions, or use as a ranking feature.

Run the API locally from the repository root:

```powershell
python -m uvicorn main:app --app-dir services/scoring-service --host 127.0.0.1 --port 8004
```

Run the focused tests from the repository root:

```powershell
python -m pytest tests/test_scoring -q
```
