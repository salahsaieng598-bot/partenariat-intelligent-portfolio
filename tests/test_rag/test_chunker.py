"""Unit tests for the RAG document chunker."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

# Allow running this file directly with `python tests/.../test_chunker.py`.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from services.rag.chunker import DocumentChunker, chunk_document


def _build_word_sequence(total_words: int, prefix: str = "mot") -> str:
    """Create deterministic whitespace-separated words for chunking tests."""
    return " ".join(f"{prefix}{index}" for index in range(total_words))


class TestDocumentChunker(unittest.TestCase):
    """Validate TXT extraction and chunking behavior for Step 1."""

    def _make_path(self, temp_dir: str, name: str) -> Path:
        """Build a file path inside the temporary test directory."""
        return Path(temp_dir) / name

    def test_pdf_surrogates_do_not_reach_embedding_tokenizer(self) -> None:
        """Malformed PDF characters must not invalidate otherwise usable text."""
        text = "Obligations réciproques au Maroc et confidentialité. الشراكة \U0001f4c4 "
        chunks = DocumentChunker().split_text(text + "\ud800 défaut \udfff", "legal.pdf")
        self.assertEqual(len(chunks), 1)
        encoded = chunks[0].page_content.encode("utf-8")
        self.assertIn(text.encode("utf-8"), encoded)
        self.assertEqual(chunks[0].page_content.count("\ufffd"), 2)

    def test_chunk_document_splits_txt_with_overlap_and_metadata(self) -> None:
        """TXT chunking should keep the expected size, overlap, and metadata."""
        with tempfile.TemporaryDirectory() as temp_dir:
            file_path = self._make_path(temp_dir, "sample_rag.txt")
            file_path.write_text(_build_word_sequence(900), encoding="utf-8")
            chunks = chunk_document(file_path)

        self.assertEqual(len(chunks), 3)
        self.assertEqual([len(chunk["text"].split()) for chunk in chunks], [400, 400, 200])
        self.assertEqual([chunk["source"] for chunk in chunks], ["sample_rag.txt"] * 3)
        self.assertEqual([chunk["chunk_id"] for chunk in chunks], [
            "sample_rag_chunk_0001",
            "sample_rag_chunk_0002",
            "sample_rag_chunk_0003",
        ])

        # The second and third chunks should start 50 words before the previous one ends.
        first_words = chunks[0]["text"].split()
        second_words = chunks[1]["text"].split()
        third_words = chunks[2]["text"].split()

        self.assertEqual(first_words[-50:], second_words[:50])
        self.assertEqual(second_words[-50:], third_words[:50])

    def test_chunk_document_discards_short_chunks(self) -> None:
        """Chunking should return no chunks when extracted text is shorter than 50 chars."""
        with tempfile.TemporaryDirectory() as temp_dir:
            file_path = self._make_path(temp_dir, "short.txt")
            file_path.write_text("texte trop court pour etre garde", encoding="utf-8")
            chunks = chunk_document(file_path)

        self.assertEqual(chunks, [])

    def test_chunk_document_handles_txt_encoding_fallback(self) -> None:
        """TXT extraction should support fallback encodings for accented and Arabic text."""
        with tempfile.TemporaryDirectory() as temp_dir:
            file_path = self._make_path(temp_dir, "multilingual.txt")
            arabic_text = (
                "\u0645\u0631\u062d\u0628\u0627 "
                "\u0628\u0627\u0644\u0634\u0631\u0627\u0643\u0629 "
                "\u0627\u0644\u062a\u062c\u0627\u0631\u064a\u0629 "
                "\u0648\u062a\u0628\u0627\u062f\u0644 "
                "\u0627\u0644\u0645\u0639\u0644\u0648\u0645\u0627\u062a "
                "\u0628\u0634\u0643\u0644 \u0627\u0645\u0646 "
                "\u0648\u0645\u0646\u0638\u0645."
            )
            content = (
                "Accord de confidentialite au Maroc avec responsabilite et conformite. "
                f"{arabic_text}"
            )
            file_path.write_bytes(content.encode("cp1256"))
            chunks = chunk_document(file_path)

        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0]["source"], "multilingual.txt")
        self.assertIn("Accord de confidentialite", chunks[0]["text"])
        self.assertIn("\u0645\u0631\u062d\u0628\u0627", chunks[0]["text"])

    def test_chunk_document_rejects_unsupported_extension(self) -> None:
        """Unsupported file extensions should raise a clear error."""
        with tempfile.TemporaryDirectory() as temp_dir:
            file_path = self._make_path(temp_dir, "unsupported.md")
            file_path.write_text("contenu valide mais extension non supportee", encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "Unsupported file type"):
                chunk_document(file_path)


if __name__ == "__main__":
    unittest.main()
