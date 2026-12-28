"""Unit tests for the corpus-backed pedagogical advisory retriever."""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

MODULE_PATH = PROJECT_ROOT / "services" / "dialogue-service" / "pipeline" / "advisory_retriever.py"
MODULE_SPEC = importlib.util.spec_from_file_location(
    "dialogue_advisory_retriever",
    MODULE_PATH,
)
if MODULE_SPEC is None or MODULE_SPEC.loader is None:
    raise ImportError(f"Unable to load Advisory retriever module from {MODULE_PATH}")
advisory_retriever_module = importlib.util.module_from_spec(MODULE_SPEC)
sys.modules[MODULE_SPEC.name] = advisory_retriever_module
MODULE_SPEC.loader.exec_module(advisory_retriever_module)

AdvisoryChunk = advisory_retriever_module.AdvisoryChunk
AdvisoryRetriever = advisory_retriever_module.AdvisoryRetriever
collapse_whitespace = advisory_retriever_module._collapse_whitespace


class TestAdvisoryRetriever(unittest.TestCase):
    """Validate the advisory retriever over injected corpus chunks."""

    def test_retrieve_prefers_corpus_chunk_for_distribution_question(self) -> None:
        """A distribution-law question should return the franchise/distribution corpus chunk."""
        chunk = AdvisoryChunk(
            title="Cadre juridique de la franchise et des contrats de distribution",
            excerpt=(
                "Le droit de la distribution encadre la creation et l'organisation des reseaux "
                "de distribution commerciale. Les contrats doivent preciser le territoire, "
                "l'exclusivite, la duree et la resiliation."
            ),
            source="03_partenariats_commerciaux/franchise__cadre_juridique_maroc.pdf#page=2",
            topic="franchise_distribution",
            priority="primary",
            aliases=("distribution", "distributeur", "franchise"),
            normalized_search_text="distribution distributeur franchise cadre juridique maroc",
            normalized_tokens=frozenset(
                {
                    "droit",
                    "distribution",
                    "territoire",
                    "exclusivite",
                    "duree",
                    "resiliation",
                }
            ),
        )
        retriever = AdvisoryRetriever(
            corpus_chunks=[
                chunk
            ]
        )

        result = retriever.retrieve_bundle("quel est le cadre juridique d'un contrat de distrubution au maroc")
        passages = list(result.passages)

        self.assertGreaterEqual(len(passages), 1)
        self.assertIn("distribution", passages[0].title.lower())
        self.assertEqual(passages[0].topic, "franchise_distribution")
        self.assertEqual(result.source_mode, "local_rag")
        self.assertGreater(result.best_score, 3.0)

    def test_retrieve_falls_back_to_seed_passages_when_corpus_is_empty(self) -> None:
        """The retriever should still answer NDA-style questions without corpus chunks."""
        retriever = AdvisoryRetriever(corpus_chunks=[])

        result = retriever.retrieve_bundle("Faut-il un NDA avant de partager des informations confidentielles ?")
        passages = list(result.passages)

        self.assertGreaterEqual(len(passages), 1)
        self.assertEqual(passages[0].topic, "nda")
        self.assertIn("NDA", passages[0].title)
        self.assertEqual(result.source_mode, "local_seed")

    def test_retrieve_prefers_confidentiality_chunk_over_generic_contracts_for_nda_question(self) -> None:
        """An NDA question should rank confidentiality material ahead of generic contract-law chunks."""
        confidentiality_chunk = AdvisoryChunk(
            title="Clause de confidentialite et accords cadres",
            excerpt="Un accord de confidentialite encadre la non-divulgation des informations sensibles et la restitution des documents.",
            source="confidentialite/confidentialite__clauses_et_accords_cadres.pdf#page=1",
            topic="confidentialite",
            priority="primary",
            aliases=("confidentialite", "nda", "non divulgation"),
            normalized_search_text="confidentialite nda non divulgation informations sensibles restitution",
            normalized_tokens=frozenset({"confidentialite", "nda", "divulgation", "informations", "sensibles", "restitution"}),
        )
        generic_contract_chunk = AdvisoryChunk(
            title="Code des obligations et contrats du Maroc",
            excerpt="Le code regit certaines obligations contractuelles de maniere generale.",
            source="textes_normatifs/contrats__code_obligations_contrats_maroc_consolide_2019.pdf#page=117",
            topic="contrats",
            priority="primary",
            aliases=("contrat", "obligations", "nda"),
            normalized_search_text="contrat obligations execution resiliation",
            normalized_tokens=frozenset({"contrat", "obligations", "execution", "resiliation"}),
        )
        retriever = AdvisoryRetriever(corpus_chunks=[generic_contract_chunk, confidentiality_chunk])

        result = retriever.retrieve_bundle("Que faut-il prevoir dans un NDA ?")

        self.assertGreaterEqual(len(result.passages), 1)
        self.assertEqual(result.passages[0].topic, "confidentialite")
        self.assertEqual(result.source_mode, "local_rag")

    def test_retrieve_prefers_secret_affaires_chunk_for_secret_question(self) -> None:
        """A secret-des-affaires question should prioritize the dedicated corpus chunk."""
        secret_chunk = AdvisoryChunk(
            title="La protection penale du secret des affaires",
            excerpt="Le secret des affaires se protege notamment contre la divulgation non autorisee des informations strategiques.",
            source="confidentialite/secret_affaires__protection_penale_maroc.pdf#page=1",
            topic="secret_affaires",
            priority="secondary",
            aliases=("secret des affaires", "divulgation", "savoir faire"),
            normalized_search_text="secret des affaires divulgation savoir faire informations strategiques",
            normalized_tokens=frozenset({"secret", "affaires", "divulgation", "savoir", "faire", "informations", "strategiques"}),
        )
        distribution_chunk = AdvisoryChunk(
            title="Cadre juridique de la distribution",
            excerpt="Le contrat de distribution organise le territoire et les obligations des distributeurs.",
            source="partenariats/distribution__contrat_cadre_juridique_maroc.pdf#page=2",
            topic="distribution",
            priority="primary",
            aliases=("distribution", "distributeur"),
            normalized_search_text="distribution distributeur territoire obligations",
            normalized_tokens=frozenset({"distribution", "distributeur", "territoire", "obligations"}),
        )
        retriever = AdvisoryRetriever(corpus_chunks=[distribution_chunk, secret_chunk])

        result = retriever.retrieve_bundle("Comment proteger le secret des affaires lors de negociations avec un partenaire ?")

        self.assertGreaterEqual(len(result.passages), 1)
        self.assertEqual(result.passages[0].topic, "secret_affaires")
        self.assertEqual(result.source_mode, "local_rag")

    def test_retrieve_blocks_off_topic_generic_doc_for_precontractual_comparison(self) -> None:
        """A comparison about pourparlers should not surface generic DOC chunks first."""
        precontractual_chunk = AdvisoryChunk(
            title="Les obligations precontractuelles et contractuelles au Maroc",
            excerpt="Les pourparlers, l'offre et l'accord de principe relevent de la phase precontractuelle et n'ont pas la meme portee.",
            source="guides/precontractuel__obligations_precontractuelles_contractuelles_maroc_2009.txt#section=2",
            topic="precontractuel",
            priority="primary",
            aliases=("pourparlers", "offre", "accord de principe", "lettre d intention"),
            normalized_search_text="pourparlers offre accord principe lettre intention phase precontractuelle",
            normalized_tokens=frozenset({"pourparlers", "offre", "accord", "principe", "intention", "precontractuelle"}),
        )
        generic_contract_chunk = AdvisoryChunk(
            title="Code des obligations et contrats du Maroc",
            excerpt="Le consentement doit etre libre et eclaire au moment de la signature du contrat.",
            source="textes_normatifs/contrats__code_obligations_contrats_maroc_consolide_2019.pdf#page=117",
            topic="contrats",
            priority="primary",
            aliases=("contrat", "obligations"),
            normalized_search_text="contrat obligations consentement signature",
            normalized_tokens=frozenset({"contrat", "obligations", "consentement", "signature"}),
        )
        retriever = AdvisoryRetriever(corpus_chunks=[generic_contract_chunk, precontractual_chunk])

        result = retriever.retrieve_bundle(
            "Quelle difference entre offre, invitation a entrer en pourparlers et accord de principe ?"
        )

        self.assertGreaterEqual(len(result.passages), 1)
        self.assertEqual(result.passages[0].topic, "precontractuel")
        self.assertEqual(result.source_mode, "local_rag")

    def test_retrieve_downweights_noisy_confidentiality_chunk(self) -> None:
        """Noisy confidentiality chunks should lose against cleaner specialized sources."""
        noisy_confidentiality_chunk = AdvisoryChunk(
            title="Clause de confidentialite et accords cadres",
            excerpt=(
                "La clause des quatres coins complete le preambule d'un memoire "
                "et la clause de confidentialite interdit au salarie de divulguer "
                "certaines informations."
            ),
            source="confidentialite/confidentialite__clauses_et_accords_cadres.pdf#page=2",
            topic="confidentialite",
            priority="primary",
            aliases=("confidentialite", "nda"),
            normalized_search_text="confidentialite nda clause quatres coins memoire salarie",
            normalized_tokens=frozenset({"confidentialite", "nda", "clause", "memoire", "salarie"}),
        )
        clean_nda_chunk = AdvisoryChunk(
            title="Modele d'accord de non-divulgation (NDA)",
            excerpt="L'accord de non-divulgation definit les informations protegees, l'usage autorise et la restitution des supports.",
            source="confidentialite/nda__modele_non_divulgation.pdf#page=1",
            topic="nda",
            priority="secondary",
            aliases=("nda", "non divulgation", "confidentialite"),
            normalized_search_text="nda non divulgation informations protegees usage autorise restitution",
            normalized_tokens=frozenset({"nda", "divulgation", "informations", "protegees", "usage", "restitution"}),
        )
        retriever = AdvisoryRetriever(corpus_chunks=[noisy_confidentiality_chunk, clean_nda_chunk])

        result = retriever.retrieve_bundle("Que faut-il prevoir dans un NDA ?")

        self.assertGreaterEqual(len(result.passages), 1)
        self.assertEqual(result.passages[0].topic, "nda")

    def test_ensure_index_persists_and_reuses_cache(self) -> None:
        """The advisory index should be persisted once and reused on the next load."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            temp_root = Path(tmp_dir)
            manifest_path = temp_root / "manifest.json"
            pdf_relative_path = "01_textes_normatifs/commerce__sample.pdf"
            pdf_path = temp_root / pdf_relative_path
            pdf_path.parent.mkdir(parents=True, exist_ok=True)
            pdf_path.write_bytes(b"%PDF-1.4 sample")
            manifest_path.write_text(
                json.dumps(
                    [
                        {
                            "relative_path": pdf_relative_path,
                            "title": "Code de commerce sample",
                            "topic": "commerce",
                            "priority": "primary",
                            "aliases": ["distribution", "commerce"],
                        }
                    ]
                ),
                encoding="utf-8",
            )
            cache_path = temp_root / ".advisory_cache" / "chunks.json"

            chunk = AdvisoryChunk(
                title="Code de commerce sample",
                excerpt="Le code de commerce encadre les actes de commerce et certaines obligations contractuelles.",
                source=f"{pdf_relative_path}#page=1",
                topic="commerce",
                priority="primary",
                aliases=("distribution", "commerce"),
                normalized_search_text="code commerce distribution maroc",
                normalized_tokens=frozenset({"code", "commerce", "distribution", "obligations"}),
            )

            class CountingRetriever(AdvisoryRetriever):
                def __init__(self, **kwargs: object) -> None:
                    super().__init__(**kwargs)
                    self.extract_calls = 0

                def _extract_document_chunks(self, spec: object) -> list[AdvisoryChunk]:
                    self.extract_calls += 1
                    return [chunk]

            first_retriever = CountingRetriever(
                corpus_root=temp_root,
                manifest_path=manifest_path,
                cache_path=cache_path,
            )
            first_count = first_retriever.ensure_index()

            self.assertEqual(first_count, 1)
            self.assertEqual(first_retriever.extract_calls, 1)
            self.assertTrue(cache_path.exists())

            second_retriever = CountingRetriever(
                corpus_root=temp_root,
                manifest_path=manifest_path,
                cache_path=cache_path,
            )
            second_count = second_retriever.ensure_index()

            self.assertEqual(second_count, 1)
            self.assertEqual(second_retriever.extract_calls, 0)

    def test_ensure_index_rebuilds_cache_when_source_file_changes(self) -> None:
        """Changing a corpus file should invalidate the persisted advisory cache."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            temp_root = Path(tmp_dir)
            manifest_path = temp_root / "manifest.json"
            pdf_relative_path = "03_partenariats_commerciaux/franchise__sample.pdf"
            pdf_path = temp_root / pdf_relative_path
            pdf_path.parent.mkdir(parents=True, exist_ok=True)
            pdf_path.write_bytes(b"%PDF-1.4 sample v1")
            manifest_path.write_text(
                json.dumps(
                    [
                        {
                            "relative_path": pdf_relative_path,
                            "title": "Franchise sample",
                            "topic": "franchise_distribution",
                            "priority": "primary",
                            "aliases": ["franchise", "distribution"],
                        }
                    ]
                ),
                encoding="utf-8",
            )
            cache_path = temp_root / ".advisory_cache" / "chunks.json"

            chunk = AdvisoryChunk(
                title="Franchise sample",
                excerpt="La franchise suppose une organisation contractuelle precise du territoire et de l'exclusivite.",
                source=f"{pdf_relative_path}#page=2",
                topic="franchise_distribution",
                priority="primary",
                aliases=("franchise", "distribution"),
                normalized_search_text="franchise distribution territoire exclusivite",
                normalized_tokens=frozenset({"franchise", "distribution", "territoire", "exclusivite"}),
            )

            class CountingRetriever(AdvisoryRetriever):
                def __init__(self, **kwargs: object) -> None:
                    super().__init__(**kwargs)
                    self.extract_calls = 0

                def _extract_document_chunks(self, spec: object) -> list[AdvisoryChunk]:
                    self.extract_calls += 1
                    return [chunk]

            first_retriever = CountingRetriever(
                corpus_root=temp_root,
                manifest_path=manifest_path,
                cache_path=cache_path,
            )
            self.assertEqual(first_retriever.ensure_index(), 1)
            self.assertEqual(first_retriever.extract_calls, 1)

            second_retriever = CountingRetriever(
                corpus_root=temp_root,
                manifest_path=manifest_path,
                cache_path=cache_path,
            )
            self.assertEqual(second_retriever.ensure_index(), 1)
            self.assertEqual(second_retriever.extract_calls, 0)

            pdf_path.write_bytes(b"%PDF-1.4 sample v2 with a fresh timestamp")

            third_retriever = CountingRetriever(
                corpus_root=temp_root,
                manifest_path=manifest_path,
                cache_path=cache_path,
            )
            self.assertEqual(third_retriever.ensure_index(), 1)
            self.assertEqual(third_retriever.extract_calls, 1)

    def test_ensure_index_supports_plaintext_corpus_sources(self) -> None:
        """A manifest-backed text article should be chunked and retrievable."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            temp_root = Path(tmp_dir)
            manifest_path = temp_root / "manifest.json"
            article_relative_path = "guides/precontractuel__sample_article.txt"
            article_path = temp_root / article_relative_path
            article_path.parent.mkdir(parents=True, exist_ok=True)
            article_path.write_text(
                (
                    "Titre: Lettre d intention et pourparlers\\n\\n"
                    "La phase precontractuelle couvre les pourparlers, l'offre, "
                    "l'accord de principe et les risques de s'engager trop tot "
                    "dans une lettre d intention mal redigee."
                ),
                encoding="utf-8",
            )
            manifest_path.write_text(
                json.dumps(
                    [
                        {
                            "relative_path": article_relative_path,
                            "title": "Lettre d intention et phase precontractuelle",
                            "topic": "precontractuel",
                            "priority": "secondary",
                            "aliases": ["loi", "lettre d intention", "pourparlers"],
                        }
                    ]
                ),
                encoding="utf-8",
            )
            cache_path = temp_root / ".advisory_cache" / "chunks.json"

            retriever = AdvisoryRetriever(
                corpus_root=temp_root,
                manifest_path=manifest_path,
                cache_path=cache_path,
            )

            chunk_count = retriever.ensure_index(force_rebuild=True)
            result = retriever.retrieve_bundle(
                "J'hesite a signer une LOI avec un partenaire que je connais peu.",
                top_k=3,
            )

            self.assertGreaterEqual(chunk_count, 1)
            self.assertGreaterEqual(len(result.passages), 1)
            self.assertEqual(result.passages[0].topic, "precontractuel")
            self.assertIn("#section=", result.passages[0].source)
            self.assertEqual(result.source_mode, "local_rag")

    def test_collapse_whitespace_strips_invalid_surrogates(self) -> None:
        """Unicode surrogate code points should be removed before cache persistence."""
        raw_text = "Clause\udbc0 de consentement"

        self.assertEqual(collapse_whitespace(raw_text), "Clause de consentement")


if __name__ == "__main__":
    unittest.main()
