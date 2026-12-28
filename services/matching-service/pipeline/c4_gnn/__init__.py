"""C4 GNN relational layer for partner matching.

This package implements the GraphSAGE-based C4 layer described in
`data/matching/gnn/gnn_c4_modelisation.md`:

- enterprise-to-enterprise graph (Option 1: the offer is NOT a graph node)
- canonical positive pairs built from typed partnerships only
- 10 message-passing channels (5 typed + 5 reverse)
- multi-relational message passing with confidence-weighted MEAN aggregation
- link-prediction training (BPR) on canonical partnership pairs
- offer projected at inference time into the latent space via a learned MLP
- offer priorities / partner expectations consumed as SOFT text-side signals

C4 is additive and experimental. The live matching runtime keeps it `off` by
default and enables it only when `MATCHING_C4_MODE=auto` is set explicitly.
"""
