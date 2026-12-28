"""Evaluate the trained C4 model on held-out canonical pairs.

Usage (from the repository root, after training):

    python "services/matching-service/pipeline/c4_gnn/evaluate.py"

The evaluation is leakage-free:

- the train/validation/test split is re-derived by canonical pair with the same
  seed as training
- node embeddings are recomputed on the TRAIN propagation graph only
- the TEST pairs were never seen by message passing
- GraphSAGE is compared against a feature-only baseline trained on the exact
  same splits and features
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch

logger = logging.getLogger(__name__)

NEGATIVES_PER_TEST_PAIR = 50
HITS_K = 10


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
train_module = _load_sibling("train.py")
utils_module = _load_sibling("utils.py")


def run_evaluation(artifacts_dir: str | Path | None = None) -> dict[str, Any]:
    """Compute held-out pair-prediction metrics for the trained C4 model."""
    cfg = config_module.C4Config()
    utils_module.set_global_seed(cfg.train.seed)
    artifacts = Path(artifacts_dir or cfg.artifacts_dir)
    checkpoint = torch.load(artifacts / "model.pt", map_location="cpu", weights_only=True)
    _validate_artifact_schema(checkpoint)

    run_summary = utils_module.load_json(artifacts / "run_summary.json")
    space = features_module.FeatureSpace.from_dict(
        utils_module.load_json(artifacts / "feature_space.json")
    )
    text_embeddings = np.load(artifacts / "node_text_embeddings.npy").astype(np.float32)

    staged = dataset_module.load_dataset(cfg.profiles_path, cfg.partnerships_path)
    snapshot_path = artifacts / "profiles_snapshot.json"
    if not snapshot_path.exists():
        raise ValueError(
            "C4 artifacts predate the aligned-universe format; retrain with train.py."
        )
    data = dataset_module.C4Dataset(
        profiles=list(utils_module.load_json(snapshot_path)),
        pairs=list(staged.pairs),
    )
    train_pairs, validation_pairs, test_pairs = train_module.split_pairs(
        data.pairs, cfg.train.train_fraction, cfg.train.validation_fraction, cfg.train.seed
    )
    propagation_graph = graph_module.build_graph(data, pairs=train_pairs)
    node_index = propagation_graph.node_index()
    node_features = features_module.build_node_features(data.profiles, space, text_embeddings)
    x = torch.from_numpy(node_features)
    x_pseudo = torch.from_numpy(
        np.stack(
            [
                features_module.build_enterprise_pseudo_offer_vector(
                    profile, space, text_embeddings[index]
                )
                for index, profile in enumerate(data.profiles)
            ]
        ).astype(np.float32)
    )
    adjacency_train = torch.from_numpy(propagation_graph.norm_adjacency)
    pools = train_module.build_negative_pools(propagation_graph.num_nodes, data.pairs, node_index)
    test_left, test_right = train_module._pair_index_arrays(test_pairs, node_index)

    utils_module.set_global_seed(cfg.train.seed)
    graphsage = model_module.C4GraphSage(**checkpoint["model_config"])
    graphsage.load_state_dict(checkpoint["state_dict"])
    graphsage.eval()
    with torch.no_grad():
        graphsage_embeddings = graphsage.encode_nodes(x, adjacency_train)

    graphsage_metrics = _collect_metrics(
        embeddings=graphsage_embeddings,
        left_indices=test_left,
        right_indices=test_right,
        pools=pools,
        seed=cfg.train.seed,
    )

    baseline_metrics = _train_and_evaluate_feature_only_baseline(
        x=x,
        x_pseudo=x_pseudo,
        train_pairs=train_pairs,
        validation_pairs=validation_pairs,
        test_pairs=test_pairs,
        pools=pools,
        node_index=node_index,
        cfg=cfg,
    )

    deltas = {
        "auc": round(graphsage_metrics["auc"] - baseline_metrics["auc"], 4),
        f"hits_at_{HITS_K}": round(
            graphsage_metrics[f"hits_at_{HITS_K}"] - baseline_metrics[f"hits_at_{HITS_K}"], 4
        ),
        "mrr": round(graphsage_metrics["mrr"] - baseline_metrics["mrr"], 4),
    }
    demonstrated = all(value > 0 for value in deltas.values())
    report = {
        "artifact_schema_version": checkpoint["artifact_schema_version"],
        "seed": cfg.train.seed,
        "deterministic_algorithms": utils_module.DETERMINISTIC_ALGORITHMS_ENABLED,
        "evaluation_date": datetime.now(timezone.utc).date().isoformat(),
        "canonical_pairs": len(data.pairs),
        "typed_relation_observations": data.directed_relation_count,
        "relation_channel_count": propagation_graph.num_relations,
        "split": {
            "train_pairs": len(train_pairs),
            "validation_pairs": len(validation_pairs),
            "test_pairs": len(test_pairs),
        },
        "graphsage": graphsage_metrics,
        "feature_only_baseline": baseline_metrics,
        "delta_graphsage_minus_baseline": deltas,
        "graph_value_demonstrated": demonstrated,
        "conclusion": (
            "GraphSAGE beats the feature-only baseline on all tracked metrics."
            if demonstrated
            else "GraphSAGE does not beat the feature-only baseline on every tracked metric; "
            "treat C4 as experimental synthetic enrichment only."
        ),
        "limitations": [
            "Synthetic typed partnership pairs only; no real business evidence.",
            "Small graph (90 staged nodes, 140 canonical pairs) limits statistical confidence.",
            "Held-out evaluation uses train-pair propagation only to avoid leakage.",
        ],
        "training_summary": {
            "best_epoch": run_summary.get("best_epoch"),
            "epochs_run": run_summary.get("epochs_run"),
            "text_embedder": run_summary.get("text_embedder"),
        },
    }
    utils_module.dump_json(report, artifacts / "evaluation_report.json")
    logger.info("C4 evaluation: %s", report)
    return report


def _train_and_evaluate_feature_only_baseline(
    *,
    x: torch.Tensor,
    x_pseudo: torch.Tensor,
    train_pairs: list[Any],
    validation_pairs: list[Any],
    test_pairs: list[Any],
    pools: list[np.ndarray],
    node_index: dict[str, int],
    cfg: Any,
) -> dict[str, Any]:
    """Train a no-neighbor baseline on the same pair split and evaluate it."""
    # Baseline results must not depend on RNG state consumed by GraphSAGE loading.
    utils_module.set_global_seed(cfg.train.seed)
    model = model_module.FeatureOnlyMatcher(
        input_dim=int(x.shape[1]),
        hidden_dim=cfg.model.hidden_dim,
        output_dim=cfg.model.output_dim,
        dropout=cfg.model.dropout,
    )
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=cfg.train.learning_rate,
        weight_decay=cfg.train.weight_decay,
    )
    train_left, train_right = train_module._pair_index_arrays(train_pairs, node_index)
    validation_left, validation_right = train_module._pair_index_arrays(validation_pairs, node_index)
    test_left, test_right = train_module._pair_index_arrays(test_pairs, node_index)

    rng = np.random.default_rng(cfg.train.seed)
    best_val = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    patience_left = cfg.train.early_stopping_patience
    epochs_run = 0

    for epoch in range(1, cfg.train.epochs + 1):
        epochs_run = epoch
        model.train()
        optimizer.zero_grad()
        embeddings = model.encode_nodes(x)
        anchors, negatives = train_module.sample_negative_pairs(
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
            eval_embeddings = model.encode_nodes(x)
            validation_loss = (
                _bpr_eval_loss_feature_only(
                    embeddings=eval_embeddings,
                    left_indices=validation_left,
                    right_indices=validation_right,
                    pools=pools,
                    negative_ratio=cfg.train.negative_ratio,
                    seed=cfg.train.seed,
                )
                if len(validation_left)
                else float(loss_bpr.item())
            )
        if validation_loss < best_val - 1e-5:
            best_val = validation_loss
            best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
            patience_left = cfg.train.early_stopping_patience
        else:
            patience_left -= 1
            if patience_left <= 0:
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    model.eval()
    with torch.no_grad():
        embeddings = model.encode_nodes(x)
    metrics = _collect_metrics(
        embeddings=embeddings,
        left_indices=test_left,
        right_indices=test_right,
        pools=pools,
        seed=cfg.train.seed,
    )
    metrics["epochs_run"] = epochs_run
    metrics["best_val_bpr"] = round(best_val, 6)
    return metrics


def _bpr_eval_loss_feature_only(
    *,
    embeddings: torch.Tensor,
    left_indices: np.ndarray,
    right_indices: np.ndarray,
    pools: list[np.ndarray],
    negative_ratio: int,
    seed: int,
) -> float:
    """Deterministic BPR loss helper for the feature-only baseline."""
    rng = np.random.default_rng(seed)
    anchors, negatives = train_module.sample_negative_pairs(
        rng, left_indices, right_indices, pools, negative_ratio
    )
    pos = (embeddings[left_indices] * embeddings[right_indices]).sum(dim=1, keepdim=True)
    neg = (embeddings[anchors] * embeddings[negatives]).sum(dim=-1)
    return float(model_module.bpr_loss(pos, neg).item())


def _collect_metrics(
    *,
    embeddings: torch.Tensor,
    left_indices: np.ndarray,
    right_indices: np.ndarray,
    pools: list[np.ndarray],
    seed: int,
) -> dict[str, float]:
    """Collect AUC, Hits@10, and MRR for one embedding set."""
    auc = train_module._pairwise_auc(embeddings, left_indices, right_indices, pools, seed)
    hits, mrr = _ranking_metrics(embeddings, left_indices, right_indices, pools, seed)
    return {
        "auc": round(auc, 4),
        f"hits_at_{HITS_K}": round(hits, 4),
        "mrr": round(mrr, 4),
        "negatives_per_test_pair": NEGATIVES_PER_TEST_PAIR,
    }


def _ranking_metrics(
    embeddings: torch.Tensor,
    left_indices: np.ndarray,
    right_indices: np.ndarray,
    pools: list[np.ndarray],
    seed: int,
) -> tuple[float, float]:
    """Compute Hits@K and MRR on unordered positive pairs."""
    if len(left_indices) == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    matrix = embeddings.numpy()
    hits = 0
    reciprocal_ranks: list[float] = []
    for left, right in zip(left_indices, right_indices, strict=True):
        anchor_is_left = bool(rng.integers(0, 2))
        anchor = int(left) if anchor_is_left else int(right)
        target = int(right) if anchor_is_left else int(left)
        pool = pools[anchor]
        sampled = rng.choice(
            pool, size=min(NEGATIVES_PER_TEST_PAIR, len(pool)), replace=False
        )
        candidates = np.concatenate(([target], sampled))
        scores = matrix[candidates] @ matrix[anchor]
        rank = int((scores > scores[0]).sum()) + 1
        if rank <= HITS_K:
            hits += 1
        reciprocal_ranks.append(1.0 / rank)
    return hits / len(left_indices), float(np.mean(reciprocal_ranks))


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


def main() -> None:
    """CLI entrypoint for evaluation."""
    parser = argparse.ArgumentParser(description="Evaluate the trained C4 model")
    parser.add_argument("--artifacts-dir", type=str, default=None)
    arguments = parser.parse_args()

    logging.basicConfig(level=logging.WARNING)
    report = run_evaluation(arguments.artifacts_dir)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
