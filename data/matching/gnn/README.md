# C4 GNN Dataset

This folder contains the staged dataset used by the experimental `C4` GraphSAGE layer.

## Current C4 Truth

- `profiles_fixtures_enriched.json`
  - enriched enterprise profiles
  - keeps the Matching runtime schema
  - still carries legacy enrichment fields such as `pays` and `partnered_with`
  - `partnered_with` is kept for provenance only and is **ignored** by C4
- `partnerships.json`
  - the **only** graph source used by C4
  - typed directed relations only: `distribution`, `sous_traitance`, `export`, `import`, `rd`
- `validation_report.json`
  - generation-time coverage report for the staged dataset
- `artifacts/`
  - trained C4 artifacts and evaluation outputs

## Correct C4 Counts

On the staged data dated July 30, 2026:

- 90 staged enterprise profiles
- 140 canonical typed partnership pairs
- 140 typed directional relation observations
- 5 typed relation families
- 10 message-passing channels in C4
  - 5 typed forward channels
  - 5 reverse channels generated at runtime

The old `420` count came from duplicated storage:

- 140 real typed partnership pairs in `partnerships.json`
- 280 legacy `partnered_with` rows mirrored in both directions

Those `partnered_with` rows must not be loaded, trained, counted, or imported into the C4 graph anymore.

## Runtime Scope

Active Matching layers `C1`, `C2`, and `C3` still use:

- `data/matching/profiles_fixtures.json`

The live Matching pipeline keeps C4:

- `off` by default
- enabled explicitly with `MATCHING_C4_MODE=auto`
- experimental only
- synthetic-data-backed only

## Reproducible Evaluation

The definitive July 30, 2026 run uses:

- artifact schema `c4-pair-multilabel-v2`
- seed `42`
- deterministic PyTorch algorithms
- `intfloat/multilingual-e5-base`

Two evaluations in separate Python processes produced identical results:

- GraphSAGE: AUC `0.6607`, Hits@10 `0.2857`, MRR `0.1073`
- feature-only: AUC `0.8286`, Hits@10 `0.6429`, MRR `0.1677`

GraphSAGE is below the feature-only baseline on all three metrics. C4 therefore
remains experimental and must not be presented as demonstrated business value.

## SQLite Import / Migration

- `services/dialogue-service/scripts/import_matching_profiles_to_db.py`
  - imports enterprise nodes
  - imports typed relations from `partnerships.json`
  - does **not** import `partnered_with`
- `services/dialogue-service/scripts/migrate_remove_partnered_with_edges.py`
  - explicit dry-run/apply migration for deleting legacy DB rows with
    `relationship_type='partnered_with'`
