# Matching Service

This service implements the Matching RRF pipeline used to align a structured offer
with candidate company profiles.

## Architecture Reminder

1. `C1`: semantic retrieval in ChromaDB
2. `C2`: lexical BM25 retrieval
3. `C3`: hard business-rule filtering
4. `RRF`: fusion of C1 and C2 results after C3 filtering

## C3 Rules Retained

`C3` is not a ranking layer. It is a hard elimination layer:
if a candidate fails one rule, it is removed before fusion.

### Phase 1 Criteria


1. `statut == "actif"`
2. compatible zone
3. compatible size based on partnership type
4. compatible partnership type
5. availability different from `indisponible`

### Zone Compatibility

A profile passes if:

- the intersection between offer zones and profile zones is not empty
- or a broad regional zone such as `Maghreb` covers the request
- or the zone appears in a small starter compatibility map

Starter compatibility examples:

- `Tanger` <-> `Tetouan`
- `Casablanca` <-> `Rabat`
- `Fes` <-> `Meknes`
- `Marrakech` <-> `Agadir`

This map is intentionally simple in v1 and can be extended later.

### Size Compatibility

Size is checked with a ratio:

`min(taille_offre, taille_profil) / max(taille_offre, taille_profil) >= threshold`

Starter thresholds:

- `sous-traitant`: `0.05`
- `distributeur`: `0.10`
- `co-fabricant`: `0.20`
- `partenaire technologique`: `0.10`
- generic default: `0.10`

The logic first tries to derive a numeric size from the offer
(headcount or revenue when identifiable), then compares it with the profile data.

### Partnership-Type Compatibility

The requested type in the offer must be compatible with at least one value from
`profil.types_partenariat`.

Normalization examples:

- `distributeur exclusif` -> `distributeur`
- `sous-traitance industrielle` -> `sous-traitant`
- `co-production` -> `co-fabricant`
- `R&D / innovation` -> `partenaire technologique`

### Availability

The v1 profile schema does not yet include `disponibilite` consistently.

Current implementation decision:

- if `profil.disponibilite == "indisponible"` -> eliminate the profile
- if the field is missing -> treat the profile as usable by default

This keeps the rule ready for a richer future schema without breaking the current one.

## Phase 2 Criteria

These filters are not implemented in v1:

- required minimum certification
- minimum reputation score

## Manual Run Guide

### 1. Activate the project virtual environment

```powershell
.venv\Scripts\Activate.ps1
```

### 2. Rebuild the Matching indexes

This loads `data/matching/profiles_fixtures.json`, builds the Chroma `profiles`
collection, and persists the BM25 bundle.

```powershell
python -c "import importlib.util, pathlib; p = pathlib.Path('services/matching-service/main.py'); s = importlib.util.spec_from_file_location('matching_main', p); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); from fastapi.testclient import TestClient; c = TestClient(m.app); print(c.post('/api/matching/index', json={}).json())"
```

### 3. Run a quick health check

```powershell
python -c "import importlib.util, pathlib; p = pathlib.Path('services/matching-service/main.py'); s = importlib.util.spec_from_file_location('matching_main', p); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); from fastapi.testclient import TestClient; c = TestClient(m.app); print(c.get('/health').json())"
```

### 4. Test the Matching endpoint with a sample NER payload

```powershell
python -c "import importlib.util, pathlib, json; p = pathlib.Path('services/matching-service/main.py'); s = importlib.util.spec_from_file_location('matching_main', p); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); from fastapi.testclient import TestClient; c = TestClient(m.app); payload = {'offre_id': 'demo-offre-001', 'entites': {'secteur': [{'valeur': 'informatique et IT', 'score': 0.96}], 'nace': [{'valeur': '62.01', 'score': 0.91}], 'certif': [{'valeur': 'ISO 27001', 'score': 0.88}], 'zone': [{'valeur': 'Casablanca', 'score': 0.94}], 'taille': [{'valeur': '50-100', 'score': 0.79}], 'partenaire': [{'valeur': 'partenaire technologique', 'score': 0.93}]}}; print(json.dumps(c.post('/api/matching', json=payload).json(), ensure_ascii=False, indent=2))"
```

### 5. Run the Matching test suite

```powershell
python -m unittest tests.test_matching.test_indexer tests.test_matching.test_c1_vector tests.test_matching.test_c2_lexical tests.test_matching.test_c3_rules tests.test_matching.test_rrf_fusion tests.test_matching.test_matching_service tests.test_matching.test_main
```

### 6. Run the section 11 acceptance evaluation

This uses the labeled synthetic cases from
`data/matching/acceptance_cases.json` and computes the main v1 metrics:

- `Precision@10`
- `Recall@50` before C3
- `C3` filter correctness
- `Latency p95`
- `RRF` monotonic consistency

```powershell
python scripts/evaluate_matching_acceptance.py
```

The output is a JSON report with:

- a global summary
- the target thresholds from the spec
- one result block per acceptance case
- `c3_filter_correctness = null` when the acceptance set does not yet define
  `expected_c3_pass_ids` for C3 validation

Important note:

- the current acceptance set is seeded from the synthetic fixture dataset
- it is useful for regression checks and internal validation
- for final business evaluation, replace or enrich it with labeled real-profile cases

## Storage Note

The Matching service keeps its Chroma persistent store outside the OneDrive workspace
when possible, because Chroma's SQLite backend can become unstable inside synchronized
folders on Windows.

Default path selection order:

1. `MATCHING_CHROMA_PATH` environment variable
2. `LOCALAPPDATA\partenariat-intelligent\matching_chroma_db`
3. repository fallback path

## C4 Graph Layer

`C4` is experimental and synthetic-data-backed.

Current product rule:

- default: `off`
- explicit enablement: `MATCHING_C4_MODE=auto`

Important behavior:

- without `C4`, Matching preserves the historical `C1 + C2` fusion after `C3`
- with `C4`, only `C3` survivors are scored by the graph layer
- final fusion becomes a 3-way RRF with the same `k=60`
- `C4` must never be presented as real business proof

### C4 Commands

Train:

```powershell
python "services/matching-service/pipeline/c4_gnn/train.py"
```

Evaluate:

```powershell
python "services/matching-service/pipeline/c4_gnn/evaluate.py"
```

Training and evaluation use seed `42` with deterministic PyTorch algorithms.
The definitive July 30, 2026 evaluation was reproduced identically in two
separate Python processes:

- GraphSAGE: AUC `0.6607`, Hits@10 `0.2857`, MRR `0.1073`
- feature-only: AUC `0.8286`, Hits@10 `0.6429`, MRR `0.1677`

GraphSAGE is below the feature-only baseline on all tracked metrics, so C4
remains experimental and disabled by default.

Isolated inference:

```powershell
python "services/matching-service/pipeline/c4_gnn/infer.py" --demo
```

Enable `C4` in the live Matching pipeline for one shell session:

```powershell
$env:MATCHING_C4_MODE = "auto"
```

### Legacy DB Cleanup

The SQLite import no longer loads `partnered_with`.

To inspect or remove old legacy rows explicitly:

```powershell
python "services/dialogue-service/scripts/migrate_remove_partnered_with_edges.py" --db "services/dialogue-service/data/dialogue_state.sqlite3"
python "services/dialogue-service/scripts/migrate_remove_partnered_with_edges.py" --db "services/dialogue-service/data/dialogue_state.sqlite3" --apply
```
