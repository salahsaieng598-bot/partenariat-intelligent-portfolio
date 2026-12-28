"""Train the C4 GraphSAGE model by canonical-pair link prediction and export artifacts.

Usage (from the repository root):

    python "services/matching-service/pipeline/c4_gnn/train.py"
    python "services/matching-service/pipeline/c4_gnn/train.py" --epochs 60
    python "services/matching-service/pipeline/c4_gnn/train.py" --fake-embedder

Training follows the corrected C4 design:

- positives = canonical unordered company pairs from `partnerships.json`
- `profiles[*].partnered_with` is ignored entirely
- split = 80/10/10 by canonical pair with zero overlap
- message passing uses TRAIN pairs only (no validation/test leakage)
- negatives = 5 corruptions per positive pair, excluding ALL observed positives
- loss = BPR + 0.5 * offer-projection alignment, Adam lr 3e-3, L2 1e-4
- early stopping on validation BPR loss, patience 20

Artifacts land in `data/matching/gnn/artifacts/`:
model.pt, embeddings.npy, node_text_embeddings.npy, feature_space.json,
node_ids.json, profiles_snapshot.json, run_summary.json.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any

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
graph_module = _load_sibling("graph_builder.py")
features_module = _load_sibling("features.py")
model_module = _load_sibling("model.py")
utils_module = _load_sibling("utils.py")
alignment_module = _load_sibling("alignment.py")


class HashTextEmbedder:
    """Deterministic offline text embedder for smoke runs and tests."""

    def __init__(self, dimension: int = 768) -> None:
        """Fix the output dimensionality."""
        self.dimension = dimension

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of texts deterministically."""
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        """Embed one text deterministically."""
        return self._embed(text)

    def _embed(self, text: str) -> list[float]:
        import hashlib

        seed = int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:8], "big")
        rng = np.random.default_rng(seed)
        vector = rng.standard_normal(self.dimension).astype(np.float32)
        vector /= np.linalg.norm(vector) + 1e-12
        return vector.tolist()


def split_pairs(
    pairs: list[Any],
    train_fraction: float,
    validation_fraction: float,
    seed: int,
) -> tuple[list[Any], list[Any], list[Any]]:
    """Split canonical positive pairs into train/validation/test."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(pairs))
    n_train = int(round(train_fraction * len(pairs)))
    n_val = int(round(validation_fraction * len(pairs)))
    train = [pairs[i] for i in order[:n_train]]
    validation = [pairs[i] for i in order[n_train : n_train + n_val]]
    test = [pairs[i] for i in order[n_train + n_val :]]
    return train, validation, test


def build_negative_pools(
    num_nodes: int,
    all_pairs: list[Any],
    node_index: dict[str, int],
) -> list[np.ndarray]:
    """Per node, the candidate partner indices allowed as negatives.

    Excludes the node itself and ALL observed positive partners (any split), so
    held-out positives are never sampled as negatives.
    """
    neighbors: list[set[int]] = [set() for _ in range(num_nodes)]
    for pair in all_pairs:
        left = node_index[pair.company_a_id]
        right = node_index[pair.company_b_id]
        neighbors[left].add(right)
        neighbors[right].add(left)

    pools = []
    everyone = np.arange(num_nodes)
    for node in range(num_nodes):
        blocked = neighbors[node] | {node}
        pool = np.array([i for i in everyone if i not in blocked], dtype=np.int64)
        if pool.size == 0:
            raise ValueError(
                f"Node index {node} has no valid negative pool after excluding positives."
            )
        pools.append(pool)
    return pools


def sample_negative_pairs(
    rng: np.random.Generator,
    left_indices: np.ndarray,
    right_indices: np.ndarray,
    pools: list[np.ndarray],
    k: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample k negative partner corruptions per positive canonical pair."""
    anchors = np.empty((len(left_indices), k), dtype=np.int64)
    negatives = np.empty((len(left_indices), k), dtype=np.int64)
    for row, (left, right) in enumerate(zip(left_indices, right_indices, strict=True)):
        sides = rng.integers(0, 2, size=k)
        for column, side in enumerate(sides):
            anchor = int(left) if side == 0 else int(right)
            pool = pools[anchor]
            anchors[row, column] = anchor
            negatives[row, column] = rng.choice(pool, size=1, replace=False)[0]
    return anchors, negatives


def _pair_index_arrays(
    pairs: list[Any],
    node_index: dict[str, int],
) -> tuple[np.ndarray, np.ndarray]:
    """Convert a pair list into aligned endpoint index arrays."""
    left = np.array([node_index[p.company_a_id] for p in pairs], dtype=np.int64)
    right = np.array([node_index[p.company_b_id] for p in pairs], dtype=np.int64)
    return left, right


def _bpr_eval_loss(
    embeddings: torch.Tensor,
    left_indices: np.ndarray,
    right_indices: np.ndarray,
    pools: list[np.ndarray],
    k: int,
    seed: int,
) -> float:
    """Deterministic BPR loss on a held-out pair split (fixed-seed negatives)."""
    rng = np.random.default_rng(seed)
    anchors, negatives = sample_negative_pairs(rng, left_indices, right_indices, pools, k)
    pos = (embeddings[left_indices] * embeddings[right_indices]).sum(dim=1, keepdim=True)
    neg = (embeddings[anchors] * embeddings[negatives]).sum(dim=-1)
    return float(model_module.bpr_loss(pos, neg).item())


def _pairwise_auc(
    embeddings: torch.Tensor,
    left_indices: np.ndarray,
    right_indices: np.ndarray,
    pools: list[np.ndarray],
    seed: int,
    negatives_per_positive: int = 20,
) -> float:
    """Estimate AUC = P(score_pos > score_neg) on a held-out pair split."""
    if len(left_indices) == 0:
        return float("nan")
    rng = np.random.default_rng(seed)
    anchors, negatives = sample_negative_pairs(
        rng, left_indices, right_indices, pools, negatives_per_positive
    )
    pos = (embeddings[left_indices] * embeddings[right_indices]).sum(dim=1, keepdim=True)
    neg = (embeddings[anchors] * embeddings[negatives]).sum(dim=-1)
    wins = (pos > neg).float().mean().item()
    ties = (pos == neg).float().mean().item()
    return float(wins + 0.5 * ties)


def _pair_key_set(pairs: list[Any]) -> set[tuple[str, str]]:
    """Return the canonical pair keys for one split."""
    return {(pair.company_a_id, pair.company_b_id) for pair in pairs}


def _split_overlap_counts(
    train_pairs: list[Any],
    validation_pairs: list[Any],
    test_pairs: list[Any],
) -> dict[str, int]:
    """Return exact pair-overlap counts between the three splits."""
    train_keys = _pair_key_set(train_pairs)
    validation_keys = _pair_key_set(validation_pairs)
    test_keys = _pair_key_set(test_pairs)
    return {
        "train_validation": len(train_keys & validation_keys),
        "train_test": len(train_keys & test_keys),
        "validation_test": len(validation_keys & test_keys),
    }


def run_training(
    c4_config: Any | None = None,
    text_embedder: Any | None = None,
    text_dimension: int | None = None,
    epochs_override: int | None = None,
    include_live_pool: bool = True,
    live_profiles: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run the full C4 training workflow and persist artifacts."""
    cfg = c4_config or config_module.C4Config()
    utils_module.set_global_seed(cfg.train.seed)
    started = time.perf_counter()

    staged = dataset_module.load_dataset(cfg.profiles_path, cfg.partnerships_path)
    if include_live_pool:
        pool = (
            live_profiles
            if live_profiles is not None
            else alignment_module.load_live_pool_profiles()
        )
    else:
        pool = []
    data, alignment_report = alignment_module.build_aligned_dataset(staged, pool)
    train_pairs, validation_pairs, test_pairs = split_pairs(
        data.pairs,
        cfg.train.train_fraction,
        cfg.train.validation_fraction,
        cfg.train.seed,
    )
    overlaps = _split_overlap_counts(train_pairs, validation_pairs, test_pairs)
    if any(overlaps.values()):
        raise ValueError(f"C4 split leakage detected across canonical pairs: {overlaps}")

    propagation_graph = graph_module.build_graph(data, pairs=train_pairs)
    node_index = propagation_graph.node_index()

    embedder = text_embedder or features_module.E5TextEmbedder(config_module.E5_MODEL_NAME)
    dimension = text_dimension or config_module.E5_DIMENSION
    space = features_module.build_feature_space(data.profiles, text_dimension=dimension)
    node_texts = [features_module.build_node_text(profile) for profile in data.profiles]
    text_embeddings = features_module.compute_text_embeddings_cached(
        node_texts, embedder, cache_path=cfg.artifacts_dir
    )
    node_features = features_module.build_node_features(data.profiles, space, text_embeddings)
    pseudo_offers = np.stack(
        [
            features_module.build_enterprise_pseudo_offer_vector(
                profile, space, text_embeddings[index]
            )
            for index, profile in enumerate(data.profiles)
        ]
    )

    x = torch.from_numpy(node_features)
    x_pseudo = torch.from_numpy(pseudo_offers.astype(np.float32))
    adjacency_train = torch.from_numpy(propagation_graph.norm_adjacency)
    train_left, train_right = _pair_index_arrays(train_pairs, node_index)
    validation_left, validation_right = _pair_index_arrays(validation_pairs, node_index)
    test_left, test_right = _pair_index_arrays(test_pairs, node_index)
    pools = build_negative_pools(propagation_graph.num_nodes, data.pairs, node_index)

    # Isolate model initialization from any RNG use while loading features/models.
    utils_module.set_global_seed(cfg.train.seed)
    model = model_module.C4GraphSage(
        input_dim=space.dimension,
        num_relations=propagation_graph.num_relations,
        hidden_dim=cfg.model.hidden_dim,
        output_dim=cfg.model.output_dim,
        num_layers=cfg.model.num_layers,
        dropout=cfg.model.dropout,
    )
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=cfg.train.learning_rate,
        weight_decay=cfg.train.weight_decay,
    )

    epochs = epochs_override or cfg.train.epochs
    rng = np.random.default_rng(cfg.train.seed)
    history: list[dict[str, float]] = []
    best_val = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    best_epoch = -1
    patience_left = cfg.train.early_stopping_patience

    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        embeddings = model.encode_nodes(x, adjacency_train)

        anchors, negatives = sample_negative_pairs(
            rng, train_left, train_right, pools, cfg.train.negative_ratio
        )
        pos_scores = (embeddings[train_left] * embeddings[train_right]).sum(dim=1, keepdim=True)
        neg_scores = (embeddings[anchors] * embeddings[negatives]).sum(dim=-1)
        loss_bpr = model_module.bpr_loss(pos_scores, neg_scores)

        projections = model.project_offer(x_pseudo)
        loss_proj = model_module.projection_alignment_loss(projections, embeddings)
        loss = loss_bpr + cfg.train.projection_loss_weight * loss_proj
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            eval_embeddings = model.encode_nodes(x, adjacency_train)
            validation_loss = (
                _bpr_eval_loss(
                    eval_embeddings,
                    validation_left,
                    validation_right,
                    pools,
                    cfg.train.negative_ratio,
                    cfg.train.seed,
                )
                if len(validation_left)
                else float(loss_bpr.item())
            )

        history.append(
            {
                "epoch": epoch,
                "train_loss": round(float(loss.item()), 6),
                "train_bpr": round(float(loss_bpr.item()), 6),
                "train_proj": round(float(loss_proj.item()), 6),
                "val_bpr": round(validation_loss, 6),
            }
        )
        if validation_loss < best_val - 1e-5:
            best_val = validation_loss
            best_epoch = epoch
            best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
            patience_left = cfg.train.early_stopping_patience
        else:
            patience_left -= 1
            if patience_left <= 0:
                logger.info("Early stopping at epoch %s (best epoch %s)", epoch, best_epoch)
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    model.eval()
    with torch.no_grad():
        final_embeddings = model.encode_nodes(x, adjacency_train)
        test_auc = _pairwise_auc(
            final_embeddings, test_left, test_right, pools, cfg.train.seed
        )

    artifacts_dir = Path(cfg.artifacts_dir)
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "artifact_schema_version": config_module.C4_ARTIFACT_SCHEMA_VERSION,
            "state_dict": model.state_dict(),
            "model_config": model.export_config(),
            "relation_names": propagation_graph.relation_names,
        },
        artifacts_dir / "model.pt",
    )
    np.save(artifacts_dir / "embeddings.npy", final_embeddings.numpy().astype(np.float32))
    np.save(artifacts_dir / "node_text_embeddings.npy", text_embeddings.astype(np.float32))
    utils_module.dump_json(space.to_dict(), artifacts_dir / "feature_space.json")
    utils_module.dump_json(propagation_graph.node_ids, artifacts_dir / "node_ids.json")
    utils_module.dump_json(data.profiles, artifacts_dir / "profiles_snapshot.json")

    data_snapshot = alignment_module.build_data_snapshot(
        propagation_graph.node_ids,
        alignment_report,
        pair_count=len(data.pairs),
    )
    summary = {
        "artifact_schema_version": config_module.C4_ARTIFACT_SCHEMA_VERSION,
        "seed": cfg.train.seed,
        "deterministic_algorithms": utils_module.DETERMINISTIC_ALGORITHMS_ENABLED,
        "nodes": propagation_graph.num_nodes,
        "canonical_pairs": len(data.pairs),
        "typed_relation_observations": data.directed_relation_count,
        "typed_relation_types": list(config_module.TYPED_RELATIONS),
        "relation_channel_count": propagation_graph.num_relations,
        "relation_channels": propagation_graph.relation_names,
        "message_passing_graph": "train_pairs_only",
        "split": {
            "train_pairs": len(train_pairs),
            "validation_pairs": len(validation_pairs),
            "test_pairs": len(test_pairs),
            "overlap_counts": overlaps,
        },
        "feature_dimension": space.dimension,
        "text_dimension": space.text_dimension,
        "embedding_dimension": cfg.model.output_dim,
        "epochs_run": len(history),
        "best_epoch": best_epoch,
        "best_val_bpr": round(best_val, 6),
        "test_auc": round(test_auc, 4) if test_auc == test_auc else None,
        "first_train_loss": history[0]["train_loss"] if history else None,
        "last_train_loss": history[-1]["train_loss"] if history else None,
        "duration_seconds": round(time.perf_counter() - started, 1),
        "text_embedder": type(embedder).__name__,
        "uses_synthetic_data": True,
        "synthetic_data_note": (
            "C4 is trained on synthetic typed partnership pairs; do not treat it as "
            "real business proof."
        ),
        "node_fingerprint_sha256": alignment_module.node_ids_fingerprint(
            propagation_graph.node_ids
        ),
        "data_snapshot": data_snapshot,
        "alignment": alignment_report,
        "history": history,
    }
    utils_module.dump_json(summary, artifacts_dir / "run_summary.json")
    logger.info(
        "C4 training done: %s epochs, %s canonical pairs, best val BPR %.4f (epoch %s), test AUC %s",
        summary["epochs_run"],
        summary["canonical_pairs"],
        best_val,
        best_epoch,
        summary["test_auc"],
    )
    return summary


def _align_channels(
    adjacency: torch.Tensor,
    source_graph: Any,
    reference_graph: Any,
) -> torch.Tensor:
    """Re-index a graph's adjacency channels onto the reference channel order."""
    if source_graph.relation_names == reference_graph.relation_names:
        return adjacency
    num_nodes = source_graph.num_nodes
    aligned = torch.zeros(
        (len(reference_graph.relation_names), num_nodes, num_nodes), dtype=adjacency.dtype
    )
    position = {name: i for i, name in enumerate(source_graph.relation_names)}
    for target_index, name in enumerate(reference_graph.relation_names):
        if name in position:
            aligned[target_index] = adjacency[position[name]]
    return aligned


def main() -> None:
    """CLI entrypoint for training."""
    parser = argparse.ArgumentParser(description="Train the C4 GraphSAGE layer")
    parser.add_argument("--epochs", type=int, default=None, help="Override max epochs")
    parser.add_argument(
        "--fake-embedder",
        action="store_true",
        help="Use the deterministic hash embedder instead of e5 (offline smoke)",
    )
    parser.add_argument(
        "--no-live-pool",
        action="store_true",
        help="Train on the staged graph universe only (skip live pool alignment)",
    )
    parser.add_argument("--artifacts-dir", type=str, default=None)
    arguments = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    cfg = config_module.C4Config()
    if arguments.artifacts_dir:
        import dataclasses

        cfg = dataclasses.replace(cfg, artifacts_dir=Path(arguments.artifacts_dir))

    embedder = HashTextEmbedder() if arguments.fake_embedder else None
    summary = run_training(
        cfg,
        text_embedder=embedder,
        epochs_override=arguments.epochs,
        include_live_pool=not arguments.no_live_pool,
    )

    compact = {key: value for key, value in summary.items() if key != "history"}
    print(json.dumps(compact, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
