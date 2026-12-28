"""Tests for the corrected C4 GNN layer (pairs, graph, features, workflow)."""

from __future__ import annotations

import dataclasses
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

C4_DIR = PROJECT_ROOT / "services" / "matching-service" / "pipeline" / "c4_gnn"
GNN_DATA = PROJECT_ROOT / "data" / "matching" / "gnn"


def _load(filename: str) -> Any:
    """Load one c4_gnn module with the same cache names the package uses."""
    path = C4_DIR / filename
    name = f"c4_gnn_{path.stem}"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


config_module = _load("config.py")
dataset_module = _load("dataset.py")
graph_module = _load("graph_builder.py")
features_module = _load("features.py")
model_module = _load("model.py")
train_module = _load("train.py")
evaluate_module = _load("evaluate.py")
infer_module = _load("infer.py")

TEXT_DIM = 32


def _load_staged_dataset() -> Any:
    return dataset_module.load_dataset(
        GNN_DATA / "profiles_fixtures_enriched.json",
        GNN_DATA / "partnerships.json",
    )


class StagedDatasetLoading(unittest.TestCase):
    """The staged GNN dataset must load into canonical typed pairs only."""

    def test_loads_90_profiles_and_140_canonical_pairs(self) -> None:
        data = _load_staged_dataset()
        self.assertEqual(len(data.profiles), 90)
        self.assertEqual(len(data.pairs), 140)
        self.assertEqual(data.directed_relation_count, 140)
        self.assertEqual(data.issues, [])

    def test_partnered_with_is_not_loaded_into_c4_pairs(self) -> None:
        data = _load_staged_dataset()
        relation_types = {
            relation.relation_type
            for pair in data.pairs
            for relation in pair.relations
        }
        self.assertNotIn("partnered_with", relation_types)

    def test_relation_type_distribution_is_preserved(self) -> None:
        data = _load_staged_dataset()
        counts: dict[str, int] = {}
        for pair in data.pairs:
            for relation in pair.relations:
                counts[relation.relation_type] = counts.get(relation.relation_type, 0) + 1
        self.assertEqual(
            counts,
            {"distribution": 47, "sous_traitance": 53, "import": 18, "export": 11, "rd": 11},
        )

    def test_multi_label_rows_collapse_into_one_positive_pair(self) -> None:
        profiles = [
            {"profil_id": "a", "org": "A"},
            {"profil_id": "b", "org": "B"},
        ]
        typed = [
            {
                "source_profil_id": "a",
                "target_profil_id": "b",
                "relation_type": "distribution",
            },
            {
                "source_profil_id": "b",
                "target_profil_id": "a",
                "relation_type": "import",
            },
        ]
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            profiles_path = root / "profiles.json"
            partnerships_path = root / "partnerships.json"
            profiles_path.write_text(json.dumps(profiles), encoding="utf-8")
            partnerships_path.write_text(json.dumps(typed), encoding="utf-8")
            data = dataset_module.load_dataset(profiles_path, partnerships_path)

        self.assertEqual(len(data.pairs), 1)
        pair = data.pairs[0]
        self.assertEqual(pair.pair_key, ("a", "b"))
        self.assertEqual(len(pair.relations), 2)
        self.assertEqual(
            {(relation.relation_type, relation.direction) for relation in pair.relations},
            {
                ("distribution", config_module.DIRECTION_A_TO_B),
                ("import", config_module.DIRECTION_B_TO_A),
            },
        )


class GraphConstruction(unittest.TestCase):
    """The graph must expose exactly 10 typed message-passing channels."""

    def test_graph_shape_and_channels(self) -> None:
        data = _load_staged_dataset()
        graph = graph_module.build_graph(data)
        self.assertEqual(graph.num_nodes, 90)
        self.assertEqual(graph.num_relations, 10)
        self.assertEqual(graph.adjacency.shape, (10, 90, 90))
        self.assertEqual(
            graph.relation_names,
            [
                "distribution",
                "sous_traitance",
                "export",
                "import",
                "rd",
                "rev_distribution",
                "rev_sous_traitance",
                "rev_export",
                "rev_import",
                "rev_rd",
            ],
        )

    def test_reverse_channels_transpose_typed_edges(self) -> None:
        data = _load_staged_dataset()
        graph = graph_module.build_graph(data)
        channels = {name: index for index, name in enumerate(graph.relation_names)}
        forward = graph.adjacency[channels["import"]]
        reverse = graph.adjacency[channels["rev_import"]]
        np.testing.assert_array_equal(forward.T, reverse)

    def test_normalized_rows_sum_to_one_when_nonzero(self) -> None:
        data = _load_staged_dataset()
        graph = graph_module.build_graph(data)
        sums = graph.norm_adjacency.sum(axis=2)
        nonzero = sums[sums > 0]
        np.testing.assert_allclose(nonzero, 1.0, atol=1e-5)


class PairSplitSafety(unittest.TestCase):
    """Canonical-pair splits must be leakage-free."""

    def test_split_has_zero_pair_overlap(self) -> None:
        data = _load_staged_dataset()
        train_pairs, validation_pairs, test_pairs = train_module.split_pairs(
            data.pairs, 0.8, 0.1, 42
        )
        overlaps = train_module._split_overlap_counts(train_pairs, validation_pairs, test_pairs)
        self.assertEqual(
            overlaps,
            {"train_validation": 0, "train_test": 0, "validation_test": 0},
        )
        self.assertEqual(len(train_pairs), 112)
        self.assertEqual(len(validation_pairs), 14)
        self.assertEqual(len(test_pairs), 14)


class FeatureConstruction(unittest.TestCase):
    """Node and offer features must follow the documented layout."""

    def setUp(self) -> None:
        self.data = _load_staged_dataset()
        self.space = features_module.build_feature_space(
            self.data.profiles, text_dimension=TEXT_DIM
        )
        self.embedder = train_module.HashTextEmbedder(TEXT_DIM)

    def test_feature_matrix_shape_and_segments(self) -> None:
        texts = [features_module.build_node_text(profile) for profile in self.data.profiles]
        text_embeddings = np.asarray(self.embedder.embed_documents(texts), dtype=np.float32)
        matrix = features_module.build_node_features(
            self.data.profiles, self.space, text_embeddings
        )
        self.assertEqual(matrix.shape, (90, self.space.dimension))
        self.assertEqual(sum(width for _, width in self.space.segments()), self.space.dimension)
        self.assertEqual(len(self.space.sectors), 11)
        self.assertGreater(len(self.space.zones), 0)
        self.assertGreater(len(self.space.certifications), 0)

    def test_offer_features_use_priorities_as_text_signal(self) -> None:
        payload = {
            "offre_id": "o-1",
            "entites": {"secteur": [{"valeur": "informatique et IT", "score": 0.9}]},
            "partner_expectations": ["interfacage ERP/MES", "formation initiale"],
        }
        offer = features_module.build_offer_features(payload, self.space, self.embedder)
        stripped = dict(payload)
        stripped.pop("partner_expectations")
        neutral = features_module.build_offer_features(stripped, self.space, self.embedder)

        self.assertEqual(offer.vector.shape, (self.space.dimension,))
        self.assertIn("ERP/MES", offer.offer_text)
        self.assertIn("erp", offer.priority_tokens)
        self.assertFalse(np.allclose(offer.vector, neutral.vector))
        np.testing.assert_allclose(offer.vector[TEXT_DIM:], neutral.vector[TEXT_DIM:], atol=1e-6)

    def test_offer_side_unavailable_fields_stay_zero(self) -> None:
        payload = {"offre_id": "o-2", "entites": {"secteur": [{"valeur": "agriculture"}]}}
        offer = features_module.build_offer_features(payload, self.space, self.embedder)
        offsets = {}
        cursor = 0
        for name, width in self.space.segments():
            offsets[name] = (cursor, cursor + width)
            cursor += width
        start, end = offsets["country"]
        np.testing.assert_allclose(offer.vector[start:end], 0.0)
        for field in ("employee_count", "revenue"):
            start, end = offsets[field]
            np.testing.assert_allclose(offer.vector[start:end], 0.0)


class ModelForward(unittest.TestCase):
    """One forward pass through the GraphSAGE encoder and the offer head."""

    def test_forward_shapes_and_normalization(self) -> None:
        import torch

        data = _load_staged_dataset()
        graph = graph_module.build_graph(data)
        space = features_module.build_feature_space(data.profiles, text_dimension=TEXT_DIM)
        embedder = train_module.HashTextEmbedder(TEXT_DIM)
        texts = [features_module.build_node_text(profile) for profile in data.profiles]
        text_embeddings = np.asarray(embedder.embed_documents(texts), dtype=np.float32)
        matrix = features_module.build_node_features(data.profiles, space, text_embeddings)

        model = model_module.C4GraphSage(
            input_dim=space.dimension,
            num_relations=graph.num_relations,
            hidden_dim=16,
            output_dim=16,
        )
        model.eval()
        with torch.no_grad():
            embeddings = model.encode_nodes(
                torch.from_numpy(matrix), torch.from_numpy(graph.norm_adjacency)
            )
            projection = model.project_offer(torch.from_numpy(matrix[0]))
        self.assertEqual(tuple(embeddings.shape), (90, 16))
        self.assertEqual(tuple(projection.shape), (16,))
        np.testing.assert_allclose(np.linalg.norm(embeddings.numpy(), axis=1), 1.0, atol=1e-4)
        self.assertAlmostEqual(float(np.linalg.norm(projection.numpy())), 1.0, places=4)


class TrainingAndInferenceSmoke(unittest.TestCase):
    """The full train -> artifacts -> ranked inference workflow must run."""

    def test_two_fake_embedder_trainings_are_exactly_reproducible(self) -> None:
        with tempfile.TemporaryDirectory() as first_dir, tempfile.TemporaryDirectory() as second_dir:
            base_cfg = config_module.C4Config()
            first_cfg = dataclasses.replace(base_cfg, artifacts_dir=Path(first_dir))
            second_cfg = dataclasses.replace(base_cfg, artifacts_dir=Path(second_dir))

            first = train_module.run_training(
                first_cfg,
                text_embedder=train_module.HashTextEmbedder(TEXT_DIM),
                text_dimension=TEXT_DIM,
                epochs_override=4,
                include_live_pool=False,
            )
            second = train_module.run_training(
                second_cfg,
                text_embedder=train_module.HashTextEmbedder(TEXT_DIM),
                text_dimension=TEXT_DIM,
                epochs_override=4,
                include_live_pool=False,
            )

            self.assertEqual(first["split"], second["split"])
            self.assertEqual(first["best_epoch"], second["best_epoch"])
            self.assertEqual(first["test_auc"], second["test_auc"])
            self.assertEqual(first["seed"], second["seed"])
            self.assertTrue(first["deterministic_algorithms"])
            np.testing.assert_array_equal(
                np.load(Path(first_dir) / "embeddings.npy"),
                np.load(Path(second_dir) / "embeddings.npy"),
            )

    def test_two_feature_only_baselines_are_exactly_reproducible(self) -> None:
        data = _load_staged_dataset()
        cfg = config_module.C4Config()
        cfg = dataclasses.replace(
            cfg,
            model=dataclasses.replace(cfg.model, hidden_dim=16, output_dim=16),
            train=dataclasses.replace(
                cfg.train,
                epochs=4,
                early_stopping_patience=4,
            ),
        )
        train_pairs, validation_pairs, test_pairs = train_module.split_pairs(
            data.pairs,
            cfg.train.train_fraction,
            cfg.train.validation_fraction,
            cfg.train.seed,
        )
        graph = graph_module.build_graph(data, pairs=train_pairs)
        node_index = graph.node_index()
        space = features_module.build_feature_space(
            data.profiles,
            text_dimension=TEXT_DIM,
        )
        embedder = train_module.HashTextEmbedder(TEXT_DIM)
        texts = [features_module.build_node_text(profile) for profile in data.profiles]
        text_embeddings = np.asarray(embedder.embed_documents(texts), dtype=np.float32)
        node_features = features_module.build_node_features(
            data.profiles,
            space,
            text_embeddings,
        )
        pseudo_offers = np.stack(
            [
                features_module.build_enterprise_pseudo_offer_vector(
                    profile,
                    space,
                    text_embeddings[index],
                )
                for index, profile in enumerate(data.profiles)
            ]
        ).astype(np.float32)
        pools = train_module.build_negative_pools(
            graph.num_nodes,
            data.pairs,
            node_index,
        )
        arguments = {
            "x": torch.from_numpy(node_features),
            "x_pseudo": torch.from_numpy(pseudo_offers),
            "train_pairs": train_pairs,
            "validation_pairs": validation_pairs,
            "test_pairs": test_pairs,
            "pools": pools,
            "node_index": node_index,
            "cfg": cfg,
        }

        first = evaluate_module._train_and_evaluate_feature_only_baseline(**arguments)
        second = evaluate_module._train_and_evaluate_feature_only_baseline(**arguments)

        self.assertEqual(first, second)
        for metric in ("auc", "hits_at_10", "mrr", "epochs_run", "best_val_bpr"):
            self.assertEqual(first[metric], second[metric])

    def test_training_then_ranking_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            cfg = dataclasses.replace(
                config_module.C4Config(), artifacts_dir=Path(temp_dir)
            )
            summary = train_module.run_training(
                cfg,
                text_embedder=train_module.HashTextEmbedder(TEXT_DIM),
                text_dimension=TEXT_DIM,
                epochs_override=4,
                include_live_pool=False,
            )
            self.assertEqual(summary["nodes"], 90)
            self.assertEqual(summary["canonical_pairs"], 140)
            self.assertEqual(summary["typed_relation_observations"], 140)
            self.assertEqual(summary["relation_channel_count"], 10)
            self.assertEqual(summary["artifact_schema_version"], config_module.C4_ARTIFACT_SCHEMA_VERSION)
            self.assertEqual(summary["seed"], config_module.C4Config().train.seed)
            self.assertTrue(summary["deterministic_algorithms"])
            self.assertEqual(summary["epochs_run"], 4)
            self.assertEqual(
                summary["split"]["overlap_counts"],
                {"train_validation": 0, "train_test": 0, "validation_test": 0},
            )
            for artifact in (
                "model.pt",
                "embeddings.npy",
                "node_text_embeddings.npy",
                "feature_space.json",
                "node_ids.json",
                "profiles_snapshot.json",
                "run_summary.json",
            ):
                self.assertTrue((Path(temp_dir) / artifact).exists(), artifact)

            ranker = infer_module.C4Ranker(
                artifacts_dir=temp_dir,
                text_embedder=train_module.HashTextEmbedder(TEXT_DIM),
            )
            result = ranker.rank_offer(infer_module.DEMO_OFFER, top_n=5)
            self.assertEqual(result["layer"], "C4")
            self.assertEqual(len(result["top_N"]), 5)
            self.assertEqual([item["rank"] for item in result["top_N"]], [1, 2, 3, 4, 5])
            self.assertTrue(result["metadata"]["uses_synthetic_data"])
            self.assertTrue(result["metadata"]["experimental_only"])
            first = result["top_N"][0]
            for key in ("profil_id", "org", "c4_score", "graph_support"):
                self.assertIn(key, first)
            self.assertIn("priority_signals", result)
            self.assertIn("priority_matches", first)
            scores = [item["c4_score"] for item in result["top_N"]]
            self.assertEqual(scores, sorted(scores, reverse=True))

    def test_old_artifacts_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            cfg = dataclasses.replace(
                config_module.C4Config(), artifacts_dir=Path(temp_dir)
            )
            train_module.run_training(
                cfg,
                text_embedder=train_module.HashTextEmbedder(TEXT_DIM),
                text_dimension=TEXT_DIM,
                epochs_override=2,
                include_live_pool=False,
            )
            checkpoint_path = Path(temp_dir) / "model.pt"
            checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
            checkpoint.pop("artifact_schema_version", None)
            checkpoint["relation_names"] = checkpoint["relation_names"] + ["partnered_with"]
            torch.save(checkpoint, checkpoint_path)
            with self.assertRaisesRegex(ValueError, "unsupported schema|10 relation channels"):
                infer_module.C4Ranker(
                    artifacts_dir=temp_dir,
                    text_embedder=train_module.HashTextEmbedder(TEXT_DIM),
                )

    def test_priorities_change_the_offer_projection(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            cfg = dataclasses.replace(
                config_module.C4Config(), artifacts_dir=Path(temp_dir)
            )
            train_module.run_training(
                cfg,
                text_embedder=train_module.HashTextEmbedder(TEXT_DIM),
                text_dimension=TEXT_DIM,
                epochs_override=3,
                include_live_pool=False,
            )
            ranker = infer_module.C4Ranker(
                artifacts_dir=temp_dir,
                text_embedder=train_module.HashTextEmbedder(TEXT_DIM),
            )
            report = infer_module.run_sensitivity(ranker, infer_module.DEMO_OFFER, top_n=10)
            self.assertEqual(len(report["movements"]), 10)
            self.assertGreater(report["candidates_moved_in_top_n"], 0)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
