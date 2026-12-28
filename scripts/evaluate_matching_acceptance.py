"""Run the Matching v1 acceptance checks against a labeled evaluation set.

This script measures the acceptance criteria listed in section 11 of the Matching
specification:
- Precision@10
- Recall@50 before C3
- C3 filter correctness
- Latency p95
- RRF monotonic consistency

The script is intentionally file-based and explicit because the matching-service
directory contains a hyphen and because the output should stay easy to review.
"""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# The desktop sandbox can write safely inside the workspace but may block writes to
# AppData. For acceptance runs we therefore pin Chroma to a local project path while
# leaving the main runtime free to use its default local cache strategy.
EVAL_CHROMA_PATH = PROJECT_ROOT / ".tmp-tests" / "matching_chroma_db_eval"
os.environ.setdefault(
    "MATCHING_CHROMA_PATH",
    str(EVAL_CHROMA_PATH),
)

MATCHING_SERVICE_PATH = (
    PROJECT_ROOT / "services" / "matching-service" / "pipeline" / "matching_service.py"
)
EVALUATION_PATH = (
    PROJECT_ROOT / "services" / "matching-service" / "pipeline" / "evaluation.py"
)
DEFAULT_CASES_PATH = PROJECT_ROOT / "data" / "matching" / "acceptance_cases.json"


def _load_symbol(module_path: Path, symbol_name: str) -> Any:
    """Load one symbol from a Python file without relying on package imports.

    Args:
        module_path: Filesystem path of the module to import.
        symbol_name: Public symbol expected from that module.
    Returns:
        The loaded Python symbol.
    """
    module_name = f"acceptance_{module_path.stem}"
    module_spec = importlib.util.spec_from_file_location(module_name, module_path)
    if module_spec is None or module_spec.loader is None:
        raise ImportError(f"Unable to load module from {module_path}")

    module = importlib.util.module_from_spec(module_spec)
    sys.modules[module_name] = module
    module_spec.loader.exec_module(module)
    return getattr(module, symbol_name)


MatchingService = _load_symbol(MATCHING_SERVICE_PATH, "MatchingService")
AcceptanceCase = _load_symbol(EVALUATION_PATH, "AcceptanceCase")
AcceptanceCaseResult = _load_symbol(EVALUATION_PATH, "AcceptanceCaseResult")
is_rrf_monotonic = _load_symbol(EVALUATION_PATH, "is_rrf_monotonic")
precision_at_k = _load_symbol(EVALUATION_PATH, "precision_at_k")
recall_at_k = _load_symbol(EVALUATION_PATH, "recall_at_k")
summarize_acceptance = _load_symbol(EVALUATION_PATH, "summarize_acceptance")


def load_acceptance_cases(path: str | Path = DEFAULT_CASES_PATH) -> list[Any]:
    """Load acceptance cases from a JSON file.

    Args:
        path: JSON file containing labeled acceptance cases.
    Returns:
        Parsed AcceptanceCase instances.
    """
    cases_path = Path(path)
    payload = json.loads(cases_path.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError("Acceptance cases file must contain a JSON array")

    cases: list[Any] = []
    for item in payload:
        cases.append(
            AcceptanceCase(
                case_id=str(item["case_id"]),
                payload=dict(item["payload"]),
                relevant_profile_ids=list(item["relevant_profile_ids"]),
                expected_c3_pass_ids=item.get("expected_c3_pass_ids"),
                notes=str(item.get("notes", "")),
            )
        )
    return cases


def evaluate_case(service: Any, case: Any) -> Any:
    """Run the Matching pipeline on one case and compute its acceptance metrics.

    Args:
        service: MatchingService instance.
        case: One labeled AcceptanceCase.
    Returns:
        An AcceptanceCaseResult instance.
    """
    offre_id = str(case.payload["offre_id"])
    entites = dict(case.payload["entites"])

    # We compute the pre-C3 candidate universe explicitly because Recall@50 is
    # defined before the hard business filters are applied.
    c1_candidates = service.c1_search.search(entites, top_k=service.top_k)
    c2_candidates = service.c2_search.search(entites, top_k=service.top_k)
    pre_c3_ids = list(dict.fromkeys(
        [str(service._read_field(candidate, "profil_id", "")) for candidate in [*c1_candidates, *c2_candidates]]
    ))

    candidate_profiles = service._collect_candidate_profiles(c1_candidates, c2_candidates)
    c3_decisions = service.c3_rules.filter_profiles(candidate_profiles, entites)
    passed_c3_ids = [
        str(service._read_field(decision, "profil_id", ""))
        for decision in c3_decisions
        if bool(service._read_field(decision, "passed_c3", False))
    ]

    response = service.match({"offre_id": offre_id, "entites": entites})
    final_ids = [str(item["profil_id"]) for item in response["top_N"]]

    expected_c3_pass_ids = case.expected_c3_pass_ids
    c3_correct: bool | None = None
    if expected_c3_pass_ids is not None:
        c3_correct = sorted(passed_c3_ids) == sorted(expected_c3_pass_ids)

    return AcceptanceCaseResult(
        case_id=case.case_id,
        precision_at_10=round(
            precision_at_k(final_ids, set(case.relevant_profile_ids), k=10),
            4,
        ),
        recall_at_50=round(
            recall_at_k(pre_c3_ids, set(case.relevant_profile_ids), k=50),
            4,
        ),
        latency_ms=int(response["metadata"]["processing_time_ms"]),
        c3_correct=c3_correct,
        rrf_monotonic=is_rrf_monotonic(response["top_N"]),
        final_ids=final_ids,
        retrieved_ids_before_c3=pre_c3_ids,
        passed_c3_ids=passed_c3_ids,
    )


def main() -> None:
    """Run the full Matching acceptance evaluation and print a JSON report."""
    # The evaluation store is disposable. Recreating it on every run avoids stale or
    # corrupted Chroma files from previous sessions, which is especially helpful on
    # Windows workspaces synchronized by external tools.
    shutil.rmtree(EVAL_CHROMA_PATH, ignore_errors=True)
    EVAL_CHROMA_PATH.parent.mkdir(parents=True, exist_ok=True)

    service = MatchingService()
    # Acceptance evaluation should be self-contained. Rebuilding the indexes here
    # ensures the current fixtures are reflected in both Chroma and BM25 before any
    # metric is measured.
    service.index_profiles()
    cases = load_acceptance_cases()
    results = [evaluate_case(service, case) for case in cases]
    summary = summarize_acceptance(results)

    payload = {
        "summary": summary,
        "targets": {
            "precision_at_10_min": 0.70,
            "recall_at_50_min": 0.80,
            "c3_filter_correctness": 1.00,
            "latency_p95_ms_max": 300,
            "rrf_monotonic_rate": 1.00,
        },
        "cases": [
            {
                "case_id": result.case_id,
                "precision_at_10": result.precision_at_10,
                "recall_at_50": result.recall_at_50,
                "latency_ms": result.latency_ms,
                "c3_correct": result.c3_correct,
                "rrf_monotonic": result.rrf_monotonic,
                "final_ids": result.final_ids,
            }
            for result in results
        ],
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
