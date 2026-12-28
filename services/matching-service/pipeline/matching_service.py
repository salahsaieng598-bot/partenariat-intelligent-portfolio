"""Orchestrate the full Matching pipeline from NER input to fused partner results.

This module implements Step 7 of the Matching specification:
- receive the NER output JSON produced upstream
- run C1 semantic retrieval
- run C2 lexical retrieval
- collect the candidate profiles referenced by those retrieval layers
- apply the C3 hard business filters
- fuse the remaining candidates with RRF
- return a JSON-serializable response matching the service contract

The code is intentionally explicit and heavily commented because this orchestration
layer is where the individual retrieval blocks become one business workflow.
"""

from __future__ import annotations

import importlib.util
import logging
import os
import sys
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Any, Final

logger = logging.getLogger(__name__)

DEFAULT_TOP_N: Final[int] = 10
DEFAULT_TOP_K: Final[int] = 50
DEFAULT_MODEL_VERSION: Final[str] = "intfloat/multilingual-e5-base"

# C4 graph-layer integration mode: "off" preserves the historical 2-way
# behavior; "auto" explicitly enables the experimental C4 layer when its
# trained artifacts load successfully and falls back gracefully otherwise.
C4_MODE_ENV: Final[str] = "MATCHING_C4_MODE"
DEFAULT_C4_MODE: Final[str] = "off"


class MatchingService:
    """High-level orchestration entrypoint for the Matching pipeline."""

    def __init__(
        self,
        indexer: Any | None = None,
        c1_search: Any | None = None,
        c2_search: Any | None = None,
        c3_rules: Any | None = None,
        rrf_fusion: Any | None = None,
        model_version: str = DEFAULT_MODEL_VERSION,
        top_k: int = DEFAULT_TOP_K,
        top_n: int = DEFAULT_TOP_N,
        c4_scorer: Any | None = None,
        c4_mode: str | None = None,
    ) -> None:
        """Create the orchestration layer with optional injected dependencies.

        Args:
            indexer: Optional Matching indexer instance.
            c1_search: Optional C1 semantic search instance.
            c2_search: Optional C2 lexical search instance.
            c3_rules: Optional C3 business-rule instance.
            rrf_fusion: Optional RRF fusion instance.
            model_version: Version label reported in response metadata.
            top_k: Retrieval depth used by both C1 and C2.
            top_n: Final number of fused results to return.
            c4_scorer: Optional injected C4 scorer (tests). Must expose
                `score_candidates(offer_payload, candidate_ids)`.
            c4_mode: "off" (default historical behavior) or "auto"
                (explicit experimental enablement with graceful fallback).
                Defaults to the MATCHING_C4_MODE environment variable, then
                "off".
        Returns:
            None.
        """
        self.model_version = model_version
        self.top_k = top_k
        self.top_n = top_n

        # Dependency injection keeps the service easy to unit-test while still allowing
        # a no-argument construction path for the real application later on.
        self.indexer = indexer or self._load_local_symbol("indexer.py", "MatchingIndexer")()
        self.c1_search = c1_search or self._load_local_symbol("c1_vector.py", "MatchingVectorSearch")(
            indexer=self.indexer
        )
        self.c2_search = c2_search or self._load_local_symbol("c2_lexical.py", "MatchingLexicalSearch")(
            indexer=self.indexer
        )
        self.c3_rules = c3_rules or self._load_local_symbol("c3_rules.py", "MatchingBusinessRules")()
        self.rrf_fusion = rrf_fusion or self._load_local_symbol("rrf_fusion.py", "MatchingRRFFusion")()

        self._profiles_cache: dict[str, dict[str, Any]] | None = None
        self._priority_signals_module: Any | None = None

        # C4 graph layer: lazy, fail-safe, reversible. A load failure is cached
        # (with its reason) so a broken C4 never degrades request latency.
        self.c4_mode = str(c4_mode or os.getenv(C4_MODE_ENV, "") or DEFAULT_C4_MODE).strip().lower()
        self._c4_scorer = c4_scorer
        self._c4_load_error: str | None = None

    def index_profiles(self, profiles_path: str | Path | None = None) -> dict[str, Any]:
        """Delegate profile indexing to the configured Matching indexer.

        Args:
            profiles_path: Optional override for the profile fixtures file.
        Returns:
            A compact summary of the indexing operation.
        """
        summary = self.indexer.index_profiles_from_path(profiles_path=profiles_path)

        # Re-indexing can change the dataset, so the cached profile map must be refreshed.
        self._profiles_cache = None
        return summary

    def match(
        self,
        ner_output: dict[str, Any],
        top_n: int | None = None,
    ) -> dict[str, Any]:
        """Run the full Matching workflow for one NER payload.

        Args:
            ner_output: JSON payload emitted by the NER pipeline.
            top_n: Optional override for the number of final fused results.
        Returns:
            A JSON-serializable response matching the specification output contract.
        """
        start_time = perf_counter()
        offre_id, entites = self._validate_ner_input(ner_output)
        final_top_n = top_n if top_n is not None else self.top_n

        # Offer priorities / partner expectations become SOFT retrieval signals for
        # C1 and C2 only. They never touch `entites` (so C3 hard filters are
        # unchanged) and they can only help a candidate rank higher, never eliminate.
        priority_phrases, priority_text, priority_tokens = self._build_priority_signals(
            ner_output
        )

        # Only forward the enrichment when it exists, so offers without priorities
        # keep the exact previous behavior (and injected search stubs stay compatible).
        c1_kwargs = {"priority_text": priority_text} if priority_text else {}
        c2_kwargs = {"priority_tokens": priority_tokens} if priority_tokens else {}
        c1_candidates = self.c1_search.search(entites, top_k=self.top_k, **c1_kwargs)
        c2_candidates = self.c2_search.search(entites, top_k=self.top_k, **c2_kwargs)

        candidate_profiles = self._collect_candidate_profiles(c1_candidates, c2_candidates)
        # C3 receives the untouched entities: priorities are never hard filters.
        c3_decisions = self.c3_rules.filter_profiles(candidate_profiles, entites)
        requester_enterprise_id = str(
            ner_output.get("requester_enterprise_id") or ""
        ).strip()
        c3_decisions, requester_excluded = self._exclude_requester_profile(
            c3_decisions,
            requester_enterprise_id=requester_enterprise_id,
        )

        # C4 graph enrichment: scores ONLY the C3-surviving shortlist, then joins
        # the fusion as a third RRF layer. Any failure degrades to the exact
        # 2-way behavior with an explicit fallback reason in the metadata.
        c4_scores: dict[str, dict[str, Any]] | None = None
        c4_metadata: dict[str, Any] = {"used": False, "mode": self.c4_mode}
        if self.c4_mode != "off":
            c4_scores, c4_metadata = self._run_c4_scoring(ner_output, c3_decisions)

        fusion_kwargs: dict[str, Any] = {"c4_scores": c4_scores} if c4_scores else {}
        fused_candidates = self.rrf_fusion.fuse(
            c1_candidates=c1_candidates,
            c2_candidates=c2_candidates,
            c3_decisions=c3_decisions,
            top_n=final_top_n,
            **fusion_kwargs,
        )

        top_items = [self._serialize_item(candidate) for candidate in fused_candidates]
        # Optional, low-cost explanation: annotate which priority terms each final
        # candidate actually covers, so the result stays interpretable.
        if priority_tokens:
            self._annotate_priority_matches(top_items, priority_tokens)
        if c4_scores:
            self._annotate_c4_explanations(top_items, c4_scores)

        processing_time_ms = int(round((perf_counter() - start_time) * 1000))
        metadata: dict[str, Any] = {
            "model_version": self.model_version,
            "processing_time_ms": processing_time_ms,
            "timestamp": self._utc_now_iso(),
            "c4": c4_metadata,
            "requester_exclusion": {
                "applied": bool(requester_enterprise_id),
                "requester_enterprise_id": requester_enterprise_id or None,
                "excluded": requester_excluded,
            },
        }
        if priority_phrases:
            # Expose the signals that were injected, for a readable audit trail.
            metadata["priority_signals"] = {
                "expectations_used": priority_phrases,
                "c1_enrichment": priority_text,
                "c2_terms": priority_tokens,
            }

        response = {
            "offre_id": offre_id,
            "top_N": top_items,
            "nb_candidats_c1": len(c1_candidates),
            "nb_candidats_c2": len(c2_candidates),
            "nb_apres_filtres_c3": sum(
                1 for decision in c3_decisions if bool(self._read_field(decision, "passed_c3", False))
            ),
            "nb_final": len(fused_candidates),
            "metadata": metadata,
        }
        return response

    def _exclude_requester_profile(
        self,
        c3_decisions: list[Any],
        *,
        requester_enterprise_id: str,
    ) -> tuple[list[Any], bool]:
        """Reject the offer owner at the C3 eligibility boundary.

        The requester identifier is optional for backward compatibility. When it
        is supplied, exact stable-ID equality is the only exclusion criterion;
        organization names are deliberately ignored because they are mutable and
        can collide.
        """
        normalized_requester_id = requester_enterprise_id.strip().casefold()
        if not normalized_requester_id:
            return c3_decisions, False

        filtered_decisions: list[Any] = []
        requester_excluded = False
        for decision in c3_decisions:
            profile_id = str(self._read_field(decision, "profil_id", "")).strip()
            if profile_id.casefold() != normalized_requester_id:
                filtered_decisions.append(decision)
                continue

            filtered_decisions.append(
                {
                    "profil_id": profile_id,
                    "org": str(self._read_field(decision, "org", "")),
                    "passed_c3": False,
                    "raison_c3": "entreprise_emettrice_exclue",
                }
            )
            requester_excluded = True

        return filtered_decisions, requester_excluded

    def _build_priority_signals(
        self,
        ner_output: dict[str, Any],
    ) -> tuple[list[str], str, list[str]]:
        """Normalize `partner_expectations` into C1 text and C2 tokens (soft signals).

        Args:
            ner_output: The raw Matching request payload.
        Returns:
            A tuple of (cleaned phrases, C1 enrichment text, C2 discriminant tokens).
            All three are empty when the offer carries no usable priorities.
        """
        raw = ner_output.get("partner_expectations")
        if not isinstance(raw, list):
            return [], "", []

        helpers = self._get_priority_signals_module()
        phrases = helpers.normalize_priority_phrases(raw)
        text = helpers.build_priority_query_text(raw)
        tokens = helpers.extract_priority_tokens(raw)
        return phrases, text, tokens

    def _run_c4_scoring(
        self,
        ner_output: dict[str, Any],
        c3_decisions: list[Any],
    ) -> tuple[dict[str, dict[str, Any]] | None, dict[str, Any]]:
        """Score the C3-surviving shortlist with the C4 graph layer (fail-safe).

        Returns:
            (c4_scores, c4_metadata). `c4_scores` maps profil_id to the C4
            entry consumed by the fusion, or None on any fallback; the metadata
            always states whether C4 was used and why not, plus observability
            counters (candidates entering C4, unmapped candidates, artifact
            snapshot identity, top C4 candidates before fusion).
        """
        metadata: dict[str, Any] = {"used": False, "mode": self.c4_mode}
        survivors = [
            str(self._read_field(decision, "profil_id", ""))
            for decision in c3_decisions
            if bool(self._read_field(decision, "passed_c3", False))
        ]
        survivors = [profil_id for profil_id in survivors if profil_id]
        metadata["candidates_after_c3"] = len(survivors)
        if not survivors:
            metadata["fallback_reason"] = "no candidates passed C3"
            return None, metadata

        scorer = self._get_c4_scorer()
        if scorer is None:
            metadata["fallback_reason"] = self._c4_load_error or "C4 scorer unavailable"
            return None, metadata

        # The C4 offer payload mirrors the matching request: entities plus the
        # soft partner expectations (priorities enrich the offer-side text only).
        offer_payload: dict[str, Any] = {
            "offre_id": ner_output.get("offre_id"),
            "entites": ner_output.get("entites"),
        }
        expectations = ner_output.get("partner_expectations")
        if isinstance(expectations, list) and expectations:
            offer_payload["partner_expectations"] = expectations

        try:
            result = scorer.score_candidates(offer_payload, survivors)
        except Exception as exc:  # noqa: BLE001 - C4 must never break matching
            logger.exception("C4 scoring failed; falling back to 2-way fusion")
            metadata["fallback_reason"] = f"C4 scoring failed: {exc}"
            return None, metadata

        scored = list(result.get("scored") or [])
        unscored = list(result.get("unscored_ids") or [])
        metadata["unscored_candidates"] = unscored
        if not scored:
            metadata["fallback_reason"] = "no C3 survivor maps to a C4 graph node"
            return None, metadata

        metadata.update(
            {
                "used": True,
                "uses_synthetic_data": True,
                "evidence_note": (
                    "Experimental synthetic partnership signal only; not real business proof."
                ),
                "candidates_scored": len(scored),
                "top_c4_before_fusion": [
                    {
                        "profil_id": entry["profil_id"],
                        "rang_c4": entry["rang_c4"],
                        "c4_score": entry["c4_score"],
                    }
                    for entry in scored[:5]
                ],
                "fusion": {"strategy": "rrf_3way", "k": 60, "final_score_field": "rrf_score"},
            }
        )
        if result.get("priority_phrases"):
            metadata["priority_phrases_used"] = list(result["priority_phrases"])
        describe = getattr(scorer, "describe_artifacts", None)
        if callable(describe):
            try:
                metadata["artifacts"] = describe()
            except Exception:  # pragma: no cover - purely informational
                logger.debug("C4 artifact description failed", exc_info=True)

        return {entry["profil_id"]: entry for entry in scored}, metadata

    def _get_c4_scorer(self) -> Any | None:
        """Return the C4 scorer, lazily building it once (failure is cached)."""
        if self._c4_scorer is not None:
            return self._c4_scorer
        if self._c4_load_error is not None:
            return None
        try:
            infer_path = Path(__file__).resolve().parent / "c4_gnn" / "infer.py"
            module_name = "c4_gnn_infer"
            if module_name in sys.modules:
                module = sys.modules[module_name]
            else:
                module_spec = importlib.util.spec_from_file_location(module_name, infer_path)
                if module_spec is None or module_spec.loader is None:
                    raise ImportError(f"Unable to load C4 inference from {infer_path}")
                module = importlib.util.module_from_spec(module_spec)
                sys.modules[module_name] = module
                module_spec.loader.exec_module(module)
            self._c4_scorer = module.C4Ranker()
            logger.info("C4 scorer loaded: %s", self._c4_scorer.describe_artifacts())
            return self._c4_scorer
        except Exception as exc:  # noqa: BLE001 - cache and degrade gracefully
            self._c4_load_error = f"{type(exc).__name__}: {exc}"
            logger.warning("C4 unavailable, matching stays 2-way: %s", self._c4_load_error)
            return None

    @staticmethod
    def _annotate_c4_explanations(
        top_items: list[dict[str, Any]],
        c4_scores: dict[str, dict[str, Any]],
    ) -> None:
        """Attach the per-candidate C4 explanation hints to the final ranking."""
        for item in top_items:
            entry = c4_scores.get(str(item.get("profil_id", "")))
            if entry is None:
                continue
            explanation: dict[str, Any] = {"graph_support": entry.get("graph_support", 0)}
            if "priority_matches" in entry:
                explanation["priority_matches"] = entry["priority_matches"]
            item["c4_explanation"] = explanation

    def _annotate_priority_matches(
        self,
        top_items: list[dict[str, Any]],
        priority_tokens: list[str],
    ) -> None:
        """Attach the covered priority terms to each serialized final candidate.

        Reuses the already-cached profile map, so this stays cheap. The annotation
        is additive (a `priority_matches` list); it never changes ranking.
        """
        if not priority_tokens:
            return
        profiles_by_id = self._load_profiles_by_id()
        token_set = list(dict.fromkeys(priority_tokens))
        for item in top_items:
            profil_id = str(item.get("profil_id", ""))
            profile = profiles_by_id.get(profil_id)
            if profile is None:
                item["priority_matches"] = []
                continue
            haystack = self._profile_haystack(profile)
            item["priority_matches"] = [term for term in token_set if term in haystack]

    @staticmethod
    def _profile_haystack(profile: dict[str, Any]) -> str:
        """Build one lowercased text bag from a profile's matchable fields."""
        fragments: list[str] = [
            str(profile.get("secteur", "")),
            str(profile.get("description", "")),
        ]
        for list_field in ("keywords", "certifications", "nace_codes", "types_partenariat", "zones"):
            values = profile.get(list_field) or []
            if isinstance(values, list):
                fragments.extend(str(value) for value in values)
        return " ".join(fragments).lower()

    def _get_priority_signals_module(self) -> Any:
        """Load and cache the sibling priority-signals helper module."""
        if getattr(self, "_priority_signals_module", None) is None:
            self._priority_signals_module = self._load_local_module("priority_signals.py")
        return self._priority_signals_module

    def _collect_candidate_profiles(
        self,
        c1_candidates: list[Any],
        c2_candidates: list[Any],
    ) -> list[dict[str, Any]]:
        """Load and deduplicate the profile records referenced by retrieval.

        Args:
            c1_candidates: Semantic retrieval candidates.
            c2_candidates: Lexical retrieval candidates.
        Returns:
            Full profile dictionaries for all unique retrieval candidates.
        """
        profiles_by_id = self._load_profiles_by_id()
        candidate_ids: list[str] = []
        for candidate in [*c1_candidates, *c2_candidates]:
            profil_id = str(self._read_field(candidate, "profil_id", ""))
            if profil_id:
                candidate_ids.append(profil_id)

        unique_profiles: list[dict[str, Any]] = []
        seen_ids: set[str] = set()
        for profil_id in candidate_ids:
            if profil_id in seen_ids:
                continue
            seen_ids.add(profil_id)

            profile = profiles_by_id.get(profil_id)
            if profile is None:
                logger.warning("Profile %s was returned by retrieval but is missing from fixtures", profil_id)
                continue
            unique_profiles.append(profile)

        return unique_profiles

    def _load_profiles_by_id(self) -> dict[str, dict[str, Any]]:
        """Build and cache a profile lookup table from the fixture dataset."""
        if self._profiles_cache is None:
            profiles = self.indexer.load_profiles()
            self._profiles_cache = {
                str(profile.get("profil_id", "")): profile
                for profile in profiles
                if str(profile.get("profil_id", ""))
            }
        return self._profiles_cache

    @staticmethod
    def _validate_ner_input(ner_output: dict[str, Any]) -> tuple[str, dict[str, list[dict[str, Any]]]]:
        """Validate the minimum input contract expected from the NER pipeline.

        Args:
            ner_output: Raw NER JSON payload.
        Returns:
            The extracted offer identifier and entities dictionary.
        """
        if not isinstance(ner_output, dict):
            raise ValueError("Matching input must be a JSON object")

        offre_id = str(ner_output.get("offre_id", "")).strip()
        if not offre_id:
            raise ValueError("Matching input must include a non-empty `offre_id`")

        entites = ner_output.get("entites")
        if not isinstance(entites, dict):
            raise ValueError("Matching input must include an `entites` object")

        return offre_id, entites

    @staticmethod
    def _read_field(item: Any, field_name: str, default: Any = "") -> Any:
        """Read one field from either a dataclass-like object or a plain dictionary."""
        if item is None:
            return default
        if isinstance(item, dict):
            return item.get(field_name, default)
        return getattr(item, field_name, default)

    @staticmethod
    def _serialize_item(item: Any) -> dict[str, Any]:
        """Serialize either a dataclass-like object or a plain dictionary."""
        if isinstance(item, dict):
            return dict(item)
        if is_dataclass(item):
            return asdict(item)
        raise TypeError(f"Unsupported candidate type for serialization: {type(item)!r}")

    @staticmethod
    def _utc_now_iso() -> str:
        """Return a compact UTC timestamp suitable for API metadata."""
        return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")

    @staticmethod
    def _load_local_symbol(module_filename: str, symbol_name: str) -> Any:
        """Load one symbol from a sibling module without relying on package imports.

        The service lives under `services/matching-service/`, whose hyphen makes it
        awkward to import as a normal Python package from the repository root. This
        helper keeps the modules reusable in tests and scripts by loading siblings
        directly from file paths when dependency injection is not used.
        """
        module_path = Path(__file__).resolve().with_name(module_filename)
        module_name = f"matching_{module_path.stem}"
        module_spec = importlib.util.spec_from_file_location(module_name, module_path)
        if module_spec is None or module_spec.loader is None:
            raise ImportError(f"Unable to load module from {module_path}")

        module = importlib.util.module_from_spec(module_spec)
        sys.modules[module_name] = module
        module_spec.loader.exec_module(module)
        return getattr(module, symbol_name)

    @staticmethod
    def _load_local_module(module_filename: str) -> Any:
        """Load one sibling module (whole module object) from a direct file path.

        Mirrors `_load_local_symbol` but returns the module itself, which is handy
        for helper modules that expose several functions (e.g. priority_signals).
        """
        module_path = Path(__file__).resolve().with_name(module_filename)
        module_name = f"matching_{module_path.stem}"
        module_spec = importlib.util.spec_from_file_location(module_name, module_path)
        if module_spec is None or module_spec.loader is None:
            raise ImportError(f"Unable to load module from {module_path}")

        module = importlib.util.module_from_spec(module_spec)
        sys.modules[module_name] = module
        module_spec.loader.exec_module(module)
        return module
