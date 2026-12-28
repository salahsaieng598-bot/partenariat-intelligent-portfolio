"""C4 inference: score an offer against the trained enterprise embeddings.

Usage (from the repository root, after training):

    python "services/matching-service/pipeline/c4_gnn/infer.py" --demo
    python "services/matching-service/pipeline/c4_gnn/infer.py" --offer offer.json --top 10
    python "services/matching-service/pipeline/c4_gnn/infer.py" --sensitivity

The layer is experimental and synthetic-data-backed. It must never be
presented as real business proof.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import logging
import sys
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch

logger = logging.getLogger(__name__)


def _load_sibling(filename: str) -> Any:
    """Load one c4_gnn sibling module by file path (hyphen-safe, cached)."""
    path = Path(__file__).resolve().with_name(filename)
    name = f"c4_gnn_{path.stem}"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


config_module = _load_sibling("config.py")
dataset_module = _load_sibling("dataset.py")
features_module = _load_sibling("features.py")
model_module = _load_sibling("model.py")
utils_module = _load_sibling("utils.py")
alignment_module = _load_sibling("alignment.py")

DEFAULT_TOP_N = 10
ANCHOR_COUNT = 5

DEMO_OFFER: dict[str, Any] = {
    "offre_id": "demo-flowpilot-c4",
    "entites": {
        "secteur": [{"valeur": "informatique et IT", "score": 0.95}],
        "partenaire": [{"valeur": "partenaire technologique", "score": 0.9}],
        "zone": [{"valeur": "Casablanca", "score": 0.92}],
        "certif": [{"valeur": "ISO 9001", "score": 0.88}],
    },
    "partner_expectations": [
        "integration sur site",
        "formation initiale",
        "support post-deploiement",
        "capacite d'interfacer avec ERP/MES",
        "presence dans l'industrie automobile",
    ],
}


class C4Ranker:
    """Load the C4 artifacts once and rank candidate enterprises for offers."""

    def __init__(
        self,
        artifacts_dir: str | Path | None = None,
        text_embedder: Any | None = None,
        profiles_path: str | Path | None = None,
        partnerships_path: str | Path | None = None,
    ) -> None:
        """Load artifacts, the model, and the persisted profile snapshot."""
        cfg = config_module.C4Config()
        self.artifacts_dir = Path(artifacts_dir or cfg.artifacts_dir)
        if not (self.artifacts_dir / "model.pt").exists():
            raise FileNotFoundError(
                f"C4 artifacts not found in {self.artifacts_dir}. Run train.py first."
            )

        checkpoint = torch.load(
            self.artifacts_dir / "model.pt", map_location="cpu", weights_only=True
        )
        self._validate_artifact_schema(checkpoint)
        self.model = model_module.C4GraphSage(**checkpoint["model_config"])
        self.model.load_state_dict(checkpoint["state_dict"])
        self.model.eval()
        self.relation_names: list[str] = list(checkpoint["relation_names"])
        self.artifact_schema_version = str(checkpoint["artifact_schema_version"])

        self.embeddings = torch.from_numpy(
            np.load(self.artifacts_dir / "embeddings.npy").astype(np.float32)
        )
        self.node_text_embeddings = np.load(
            self.artifacts_dir / "node_text_embeddings.npy"
        ).astype(np.float32)
        self.space = features_module.FeatureSpace.from_dict(
            utils_module.load_json(self.artifacts_dir / "feature_space.json")
        )
        self.node_ids: list[str] = list(
            utils_module.load_json(self.artifacts_dir / "node_ids.json")
        )
        self._node_index: dict[str, int] = {
            node_id: index for index, node_id in enumerate(self.node_ids)
        }

        summary_path = self.artifacts_dir / "run_summary.json"
        self.run_summary: dict[str, Any] = (
            utils_module.load_json(summary_path) if summary_path.exists() else {}
        )
        self.data_snapshot: dict[str, Any] = dict(self.run_summary.get("data_snapshot") or {})
        self._verify_artifact_compatibility()

        snapshot_path = self.artifacts_dir / "profiles_snapshot.json"
        if not snapshot_path.exists():
            raise ValueError(
                "C4 artifacts predate the aligned-universe format "
                "(profiles_snapshot.json missing). Retrain with train.py."
            )
        self.profiles: list[dict[str, Any]] = list(utils_module.load_json(snapshot_path))
        if [str(profile.get("profil_id")) for profile in self.profiles] != self.node_ids:
            raise ValueError(
                "C4 profiles snapshot does not align with node_ids.json; retrain C4."
            )

        data = dataset_module.load_dataset(
            profiles_path or cfg.profiles_path,
            partnerships_path or cfg.partnerships_path,
        )
        self.neighbor_sets = self._build_neighbor_sets(data.pairs)
        self.text_embedder = text_embedder or self._default_embedder()

    @staticmethod
    def _validate_artifact_schema(checkpoint: dict[str, Any]) -> None:
        """Reject legacy 11-channel artifacts explicitly."""
        version = str(checkpoint.get("artifact_schema_version") or "").strip()
        if version != config_module.C4_ARTIFACT_SCHEMA_VERSION:
            raise ValueError(
                "C4 artifacts use an unsupported schema. "
                f"Expected {config_module.C4_ARTIFACT_SCHEMA_VERSION}, got {version or 'missing'}."
            )
        relation_names = list(checkpoint.get("relation_names") or [])
        if len(relation_names) != 10:
            raise ValueError(
                f"C4 artifacts must expose 10 relation channels, got {len(relation_names)}."
            )

    def _verify_artifact_compatibility(self) -> None:
        """Refuse stale or internally inconsistent artifacts."""
        if len(self.node_ids) != int(self.embeddings.shape[0]):
            raise ValueError(
                f"C4 artifacts inconsistent: {len(self.node_ids)} node ids vs "
                f"{int(self.embeddings.shape[0])} embeddings. Retrain C4."
            )
        recorded = str(self.data_snapshot.get("node_ids_sha256") or "")
        if recorded:
            actual = alignment_module.node_ids_fingerprint(self.node_ids)
            if actual != recorded:
                raise ValueError(
                    "C4 artifacts are stale: node universe fingerprint mismatch "
                    f"(recorded {recorded[:12]}..., actual {actual[:12]}...). Retrain C4."
                )

    def _build_neighbor_sets(self, pairs: list[Any]) -> list[set[int]]:
        """Project the staged canonical pairs onto the artifact node indices."""
        neighbor_sets: list[set[int]] = [set() for _ in self.node_ids]
        for pair in pairs:
            left = self._node_index.get(pair.company_a_id)
            right = self._node_index.get(pair.company_b_id)
            if left is None or right is None:
                continue
            neighbor_sets[left].add(right)
            neighbor_sets[right].add(left)
        return neighbor_sets

    def score_candidates(
        self,
        offer_payload: Mapping[str, Any],
        candidate_ids: list[str],
    ) -> dict[str, Any]:
        """Score ONLY the given candidates for one offer (integration path)."""
        offer = features_module.build_offer_features(
            offer_payload, self.space, self.text_embedder
        )
        with torch.no_grad():
            projection = self.model.project_offer(torch.from_numpy(offer.vector))
            all_scores = (self.embeddings @ projection).numpy()

        anchors = self._content_anchors(offer.vector)
        mapped: list[tuple[str, int]] = []
        unscored: list[str] = []
        for candidate_id in candidate_ids:
            node = self._node_index.get(str(candidate_id))
            if node is None:
                unscored.append(str(candidate_id))
            else:
                mapped.append((str(candidate_id), node))

        mapped.sort(key=lambda item: (-float(all_scores[item[1]]), item[0]))
        scored: list[dict[str, Any]] = []
        for rank, (candidate_id, node) in enumerate(mapped, start=1):
            entry: dict[str, Any] = {
                "profil_id": candidate_id,
                "c4_score": round(float(all_scores[node]), 6),
                "rang_c4": rank,
                "graph_support": self._graph_support(node, anchors),
            }
            if offer.priority_tokens:
                entry["priority_matches"] = self._priority_matches(
                    self.profiles[node], offer.priority_tokens
                )
            scored.append(entry)

        return {
            "scored": scored,
            "unscored_ids": unscored,
            "offer_text": offer.offer_text,
            "priority_phrases": offer.priority_phrases,
        }

    def describe_artifacts(self) -> dict[str, Any]:
        """Compact artifact identity block for response metadata / logging."""
        return {
            "artifact_schema_version": self.artifact_schema_version,
            "nodes": len(self.node_ids),
            "embedding_dimension": int(self.embeddings.shape[1]),
            "node_ids_sha256": str(self.data_snapshot.get("node_ids_sha256") or "")[:12],
            "trained_at": self.data_snapshot.get("created_at"),
            "canonical_pairs": self.run_summary.get("canonical_pairs"),
            "relation_channel_count": self.run_summary.get("relation_channel_count"),
            "uses_synthetic_data": bool(self.run_summary.get("uses_synthetic_data", True)),
            "text_embedder": self.run_summary.get("text_embedder"),
        }

    def rank_offer(
        self,
        offer_payload: Mapping[str, Any],
        top_n: int = DEFAULT_TOP_N,
    ) -> dict[str, Any]:
        """Rank all candidate enterprises for one offer payload."""
        offre_id = str(offer_payload.get("offre_id") or "").strip()
        if not offre_id:
            raise ValueError("C4 offer payload must include a non-empty `offre_id`")

        offer = features_module.build_offer_features(
            offer_payload, self.space, self.text_embedder
        )
        with torch.no_grad():
            projection = self.model.project_offer(torch.from_numpy(offer.vector))
            scores = (self.embeddings @ projection).numpy()

        anchors = self._content_anchors(offer.vector)
        order = np.argsort(-scores)
        ranked: list[dict[str, Any]] = []
        for rank, node in enumerate(order[: max(1, top_n)], start=1):
            profile = self.profiles[node]
            item: dict[str, Any] = {
                "profil_id": self.node_ids[node],
                "org": str(profile.get("org", "")),
                "c4_score": round(float(scores[node]), 6),
                "rank": rank,
                "graph_support": self._graph_support(int(node), anchors),
            }
            if offer.priority_tokens:
                item["priority_matches"] = self._priority_matches(
                    profile, offer.priority_tokens
                )
            ranked.append(item)

        response: dict[str, Any] = {
            "offre_id": offre_id,
            "layer": "C4",
            "top_N": ranked,
            "anchors": [
                {"profil_id": self.node_ids[index], "org": str(self.profiles[index].get("org", ""))}
                for index in anchors
            ],
            "metadata": {
                "model": "c4-graphsage-pair-v2",
                "artifact_schema_version": self.artifact_schema_version,
                "embedding_dimension": int(self.embeddings.shape[1]),
                "nodes": int(self.embeddings.shape[0]),
                "canonical_pairs": self.run_summary.get("canonical_pairs"),
                "offer_text": offer.offer_text,
                "uses_synthetic_data": True,
                "experimental_only": True,
                "evidence_note": (
                    "Synthetic typed partnership signal only; not real business proof."
                ),
            },
        }
        if offer.priority_phrases:
            response["priority_signals"] = {
                "expectations_used": offer.priority_phrases,
                "tokens": offer.priority_tokens,
            }
        return response

    def _content_anchors(self, offer_vector: np.ndarray) -> list[int]:
        """Top content-similar enterprises used as graph-explanation anchors."""
        offer_text_vector = offer_vector[: self.space.text_dimension]
        norm = float(np.linalg.norm(offer_text_vector))
        if norm <= 0:
            return []
        similarities = self.node_text_embeddings @ (offer_text_vector / norm)
        return [int(index) for index in np.argsort(-similarities)[:ANCHOR_COUNT]]

    def _graph_support(self, node: int, anchors: list[int]) -> int:
        """Count the candidate's direct partners among the offer's content anchors."""
        if not anchors:
            return 0
        neighborhood = self.neighbor_sets[node]
        return sum(1 for anchor in anchors if anchor in neighborhood and anchor != node)

    @staticmethod
    def _priority_matches(profile: Mapping[str, Any], tokens: list[str]) -> list[str]:
        """Return the priority tokens covered by one candidate profile."""
        fragments = [
            str(profile.get("secteur", "")),
            str(profile.get("description", "")),
        ]
        for list_field in ("keywords", "certifications", "nace_codes", "types_partenariat", "zones"):
            values = profile.get(list_field) or []
            if isinstance(values, list):
                fragments.extend(str(value) for value in values)
        haystack = " ".join(fragments).lower()
        return [token for token in tokens if token in haystack]

    def _default_embedder(self) -> Any:
        """Pick the embedder matching the one used at training time."""
        if str(self.run_summary.get("text_embedder")) == "HashTextEmbedder":
            train_module = _load_sibling("train.py")
            logger.info("C4 artifacts were trained with the hash embedder; reusing it")
            return train_module.HashTextEmbedder(self.space.text_dimension)
        return features_module.E5TextEmbedder(config_module.E5_MODEL_NAME)


def run_sensitivity(
    ranker: C4Ranker,
    offer_payload: Mapping[str, Any],
    top_n: int = DEFAULT_TOP_N,
) -> dict[str, Any]:
    """Compare the C4 ranking of one offer with and without its priorities."""
    stripped = dict(offer_payload)
    stripped.pop("partner_expectations", None)

    without = ranker.rank_offer(stripped, top_n=len(ranker.node_ids))
    with_priorities = ranker.rank_offer(offer_payload, top_n=len(ranker.node_ids))

    rank_without = {item["profil_id"]: item["rank"] for item in without["top_N"]}
    movements = []
    for item in with_priorities["top_N"][:top_n]:
        profil_id = item["profil_id"]
        before = rank_without.get(profil_id)
        movements.append(
            {
                "profil_id": profil_id,
                "org": item["org"],
                "rank_without_priorities": before,
                "rank_with_priorities": item["rank"],
                "delta": (before - item["rank"]) if before is not None else None,
                "priority_matches": item.get("priority_matches", []),
            }
        )
    changed = sum(1 for movement in movements if movement["delta"])
    return {
        "offre_id": str(offer_payload.get("offre_id") or ""),
        "priorities": list(offer_payload.get("partner_expectations") or []),
        "top_n": top_n,
        "candidates_moved_in_top_n": changed,
        "movements": movements,
    }


def main() -> None:
    """CLI entrypoint for C4 inference."""
    parser = argparse.ArgumentParser(description="Run C4 inference for one offer")
    parser.add_argument("--offer", type=str, default=None, help="Path to an offer JSON payload")
    parser.add_argument("--demo", action="store_true", help="Use the built-in demo offer")
    parser.add_argument(
        "--sensitivity",
        action="store_true",
        help="Rank the offer with and without priorities and report rank deltas",
    )
    parser.add_argument("--top", type=int, default=DEFAULT_TOP_N)
    parser.add_argument("--artifacts-dir", type=str, default=None)
    arguments = parser.parse_args()

    logging.basicConfig(level=logging.WARNING)
    if arguments.offer:
        offer_payload = utils_module.load_json(arguments.offer)
    elif arguments.demo or arguments.sensitivity:
        offer_payload = DEMO_OFFER
    else:
        parser.error("Provide --offer PATH, --demo, or --sensitivity")
        return

    ranker = C4Ranker(artifacts_dir=arguments.artifacts_dir)
    if arguments.sensitivity:
        result = run_sensitivity(ranker, offer_payload, top_n=arguments.top)
    else:
        result = ranker.rank_offer(offer_payload, top_n=arguments.top)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
