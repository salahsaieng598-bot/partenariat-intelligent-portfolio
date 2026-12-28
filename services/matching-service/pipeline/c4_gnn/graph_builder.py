"""Build the multi-relational enterprise graph consumed by the C4 model.

Implements the corrected C4 design:

- homogeneous enterprise graph
- canonical positive examples are unordered company pairs
- message passing still preserves typed DIRECTIONAL transformations
- only the five typed relations are loaded from data
- the five reverse channels are generated at runtime

The output stays framework-light: per-channel dense adjacency matrices as numpy
arrays, row-normalized for confidence-weighted MEAN aggregation. At 90 nodes
and 10 channels this remains tiny and CPU-friendly.
"""

from __future__ import annotations

import importlib.util
import logging
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:  # pragma: no cover - typing only
    from dataset import C4Dataset, CanonicalPair  # noqa: F401

logger = logging.getLogger(__name__)


def _load_config_module() -> Any:
    """Load the sibling config module without relying on package imports."""
    path = Path(__file__).resolve().with_name("config.py")
    name = "c4_gnn_config"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


config_module = _load_config_module()


@dataclass
class EnterpriseGraph:
    """The dense multi-relational graph representation used by the model.

    Attributes:
        node_ids: profil_id per node index (defines the node order everywhere).
        relation_names: channel names in stable order (5 typed + 5 reverse).
        adjacency: float32 array [R, N, N]; entry [r, v, u] is the confidence of
            the edge u -> v in channel r (row v aggregates its in-neighbors).
        norm_adjacency: adjacency row-normalized per (r, v) so a matmul computes
            the confidence-weighted MEAN over in-neighbors.
        observed_pairs: canonical positive pairs used to build this graph.
    """

    node_ids: list[str]
    relation_names: list[str]
    adjacency: np.ndarray
    norm_adjacency: np.ndarray
    observed_pairs: list["CanonicalPair"]

    @property
    def num_nodes(self) -> int:
        """Number of enterprise nodes."""
        return len(self.node_ids)

    @property
    def num_relations(self) -> int:
        """Number of message-passing channels (5 typed + 5 reverse)."""
        return len(self.relation_names)

    def node_index(self) -> dict[str, int]:
        """Return the profil_id -> node index lookup."""
        return {profil_id: index for index, profil_id in enumerate(self.node_ids)}

    def neighbor_sets(self) -> list[set[int]]:
        """Return, per node, the set of neighbors across all channels."""
        union = (self.adjacency.sum(axis=0) + self.adjacency.sum(axis=0).T) > 0
        return [set(np.flatnonzero(union[v]).tolist()) for v in range(self.num_nodes)]


def build_graph(
    dataset: "C4Dataset",
    pairs: list["CanonicalPair"] | None = None,
) -> EnterpriseGraph:
    """Build the dense multi-relational graph from canonical typed pairs.

    Args:
        dataset: The loaded C4 dataset (defines nodes and default pairs).
        pairs: Optional pair subset override. Training passes only the train
            split here so held-out pairs never leak into message passing.
    Returns:
        An `EnterpriseGraph` with per-channel confidence-weighted adjacency.
    """
    observed_pairs = list(pairs if pairs is not None else dataset.pairs)
    node_ids = dataset.profile_ids
    index_of = {profil_id: index for index, profil_id in enumerate(node_ids)}
    num_nodes = len(node_ids)

    relation_names = [
        *config_module.TYPED_RELATIONS,
        *[f"{config_module.REVERSE_PREFIX}{name}" for name in config_module.TYPED_RELATIONS],
    ]
    channel_of = {name: index for index, name in enumerate(relation_names)}
    adjacency = np.zeros((len(relation_names), num_nodes, num_nodes), dtype=np.float32)

    directed_relations = 0
    for pair in observed_pairs:
        node_a = index_of[pair.company_a_id]
        node_b = index_of[pair.company_b_id]
        for relation in pair.relations:
            directed_relations += 1
            if relation.direction == config_module.DIRECTION_A_TO_B:
                source, target = node_a, node_b
            else:
                source, target = node_b, node_a
            confidence = float(relation.confidence)
            forward_channel = channel_of[relation.relation_type]
            reverse_channel = channel_of[f"{config_module.REVERSE_PREFIX}{relation.relation_type}"]
            adjacency[forward_channel, target, source] = max(
                adjacency[forward_channel, target, source], confidence
            )
            adjacency[reverse_channel, source, target] = max(
                adjacency[reverse_channel, source, target], confidence
            )

    row_sums = adjacency.sum(axis=2, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        norm_adjacency = np.where(row_sums > 0, adjacency / row_sums, 0.0).astype(
            np.float32
        )

    graph = EnterpriseGraph(
        node_ids=node_ids,
        relation_names=relation_names,
        adjacency=adjacency,
        norm_adjacency=norm_adjacency,
        observed_pairs=observed_pairs,
    )
    logger.info(
        "C4 graph built: %s nodes, %s canonical pairs, %s directed typed relations, %s channels",
        graph.num_nodes,
        len(observed_pairs),
        directed_relations,
        graph.num_relations,
    )
    return graph
