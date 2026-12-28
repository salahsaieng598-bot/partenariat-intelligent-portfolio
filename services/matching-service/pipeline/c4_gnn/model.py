"""Torch-native multi-relational GraphSAGE encoder + offer projection MLP.

Implements the modelisation's section 5 equations without torch-geometric
(which is not installed in this environment - the torch-native fallback is the
sanctioned pragmatic path). At 90 nodes, full-batch dense message passing per
relation channel is exact, fast, and dependency-free:

    m_r(v)  = MEAN_{u in N_r(v)} [ c_uv * W_r h_u ]     (confidence-weighted MEAN)
    m(v)    = mean over relation channels present at v
    h_v     = ReLU(W_self h_v + W_neigh m(v))           then dropout, L2 norm

The dense normalized adjacency A_r (row v = in-neighbors of v, rows summing to
1) turns the per-relation MEAN into a single matmul: m_r = A_r @ (H W_r^T).

The offer-side encoder (section 6.2) shares the initial projection W_proj and
adds a 2-layer MLP head that aligns offer pseudo-profiles with the graph-aware
enterprise embeddings.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn


class RelationalSageLayer(nn.Module):
    """One confidence-weighted, multi-relational GraphSAGE layer (MEAN agg)."""

    def __init__(self, dim: int, num_relations: int) -> None:
        """Create per-relation, self, and neighbor transforms for one layer."""
        super().__init__()
        self.relation_transforms = nn.ModuleList(
            [nn.Linear(dim, dim, bias=False) for _ in range(num_relations)]
        )
        self.self_transform = nn.Linear(dim, dim)
        self.neighbor_transform = nn.Linear(dim, dim)

    def forward(
        self,
        hidden: torch.Tensor,
        norm_adjacency: torch.Tensor,
        relation_presence: torch.Tensor,
    ) -> torch.Tensor:
        """Run one message-passing step.

        Args:
            hidden: Node states [N, d].
            norm_adjacency: Row-normalized adjacency [R, N, N].
            relation_presence: Binary mask [R, N] - 1 when node v has at least
                one in-neighbor in channel r.
        Returns:
            Updated node states [N, d] (pre-normalization).
        """
        messages = torch.zeros_like(hidden)
        for r, transform in enumerate(self.relation_transforms):
            # A_r @ (H W_r^T): confidence-weighted MEAN over channel-r in-neighbors.
            messages = messages + norm_adjacency[r] @ transform(hidden)

        # Average over the relation channels actually present at each node
        # (modelisation step 2: 1/|R_v| sum_r m_r(v)).
        channel_counts = relation_presence.sum(dim=0, keepdim=True).T.clamp(min=1.0)
        messages = messages / channel_counts

        return torch.relu(self.self_transform(hidden) + self.neighbor_transform(messages))


class C4GraphSage(nn.Module):
    """GraphSAGE enterprise encoder + offer projection head (one latent space)."""

    def __init__(
        self,
        input_dim: int,
        num_relations: int,
        hidden_dim: int = 128,
        output_dim: int = 128,
        num_layers: int = 2,
        dropout: float = 0.3,
    ) -> None:
        """Build the shared input projection, SAGE layers, and offer MLP head."""
        super().__init__()
        self.input_dim = input_dim
        self.num_relations = num_relations
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.num_layers = num_layers

        # Section 3.6: shared initial projection d0 -> d_h (used by BOTH sides).
        self.input_projection = nn.Linear(input_dim, hidden_dim)
        self.layers = nn.ModuleList(
            [RelationalSageLayer(hidden_dim, num_relations) for _ in range(num_layers)]
        )
        self.dropout = nn.Dropout(dropout)

        # Section 6.2 step 3: offer alignment MLP z_q = W2 ReLU(W1 h_q + b1) + b2.
        self.offer_mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def encode_nodes(
        self,
        features: torch.Tensor,
        norm_adjacency: torch.Tensor,
    ) -> torch.Tensor:
        """Encode all enterprise nodes into L2-normalized embeddings [N, d_out]."""
        relation_presence = (norm_adjacency.sum(dim=2) > 0).float()  # [R, N]
        hidden = torch.relu(self.input_projection(features))
        hidden = self.dropout(hidden)
        for layer in self.layers:
            hidden = layer(hidden, norm_adjacency, relation_presence)
            hidden = self.dropout(hidden)
            hidden = nn.functional.normalize(hidden, p=2, dim=1)
        return hidden

    def project_offer(self, offer_features: torch.Tensor) -> torch.Tensor:
        """Project offer pseudo-profiles into the latent space (L2-normalized).

        Accepts [d0] or [B, d0]; returns the matching [d_out] or [B, d_out].
        """
        single = offer_features.dim() == 1
        batch = offer_features.unsqueeze(0) if single else offer_features
        hidden = torch.relu(self.input_projection(batch))
        projected = self.offer_mlp(hidden)
        projected = nn.functional.normalize(projected, p=2, dim=1)
        return projected.squeeze(0) if single else projected

    def forward(
        self,
        features: torch.Tensor,
        norm_adjacency: torch.Tensor,
    ) -> torch.Tensor:
        """Alias of `encode_nodes` so the module is callable naturally."""
        return self.encode_nodes(features, norm_adjacency)

    def export_config(self) -> dict[str, Any]:
        """Return the constructor arguments needed to rebuild this model."""
        return {
            "input_dim": self.input_dim,
            "num_relations": self.num_relations,
            "hidden_dim": self.hidden_dim,
            "output_dim": self.output_dim,
            "num_layers": self.num_layers,
            "dropout": float(self.dropout.p),
        }


class FeatureOnlyMatcher(nn.Module):
    """Baseline encoder that uses node features only, without neighbors.

    This baseline keeps the same offer-side projection head as C4 but removes
    all message passing, so any quality gap can be attributed to graph
    propagation rather than to the feature stack alone.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 128,
        output_dim: int = 128,
        dropout: float = 0.3,
    ) -> None:
        """Build the shared input projection and output heads."""
        super().__init__()
        self.input_projection = nn.Linear(input_dim, hidden_dim)
        self.node_projection = nn.Linear(hidden_dim, output_dim)
        self.offer_mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
        )
        self.dropout = nn.Dropout(dropout)

    def encode_nodes(self, features: torch.Tensor) -> torch.Tensor:
        """Encode enterprise nodes from features only (no message passing)."""
        hidden = torch.relu(self.input_projection(features))
        hidden = self.dropout(hidden)
        embeddings = self.node_projection(hidden)
        return nn.functional.normalize(embeddings, p=2, dim=1)

    def project_offer(self, offer_features: torch.Tensor) -> torch.Tensor:
        """Project offer pseudo-profiles into the same latent space."""
        single = offer_features.dim() == 1
        batch = offer_features.unsqueeze(0) if single else offer_features
        hidden = torch.relu(self.input_projection(batch))
        projected = self.offer_mlp(hidden)
        projected = nn.functional.normalize(projected, p=2, dim=1)
        return projected.squeeze(0) if single else projected


def bpr_loss(
    positive_scores: torch.Tensor,
    negative_scores: torch.Tensor,
) -> torch.Tensor:
    """Bayesian Personalized Ranking loss (section 8.4).

    Args:
        positive_scores: Scores of observed pairs, broadcastable to negatives.
        negative_scores: Scores of sampled non-linked pairs.
    Returns:
        The mean -log sigmoid(pos - neg). L2 regularization is applied through
        the optimizer's weight_decay (lambda = 1e-4), not here.
    """
    return -nn.functional.logsigmoid(positive_scores - negative_scores).mean()


def projection_alignment_loss(
    offer_projections: torch.Tensor,
    node_embeddings: torch.Tensor,
) -> torch.Tensor:
    """Auxiliary cosine alignment loss for the offer MLP (section 8.5).

    Both inputs are L2-normalized, so the cosine reduces to a dot product.
    """
    cosine = (offer_projections * node_embeddings).sum(dim=1)
    return (1.0 - cosine).mean()
