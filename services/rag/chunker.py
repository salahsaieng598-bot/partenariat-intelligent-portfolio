"""Document extraction and word-based chunking for the RAG pipeline."""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Final, TypedDict

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

logger = logging.getLogger(__name__)

# Project-level chunking settings from the RAG specification.
CHUNK_SIZE_WORDS: Final[int] = 400
CHUNK_OVERLAP_WORDS: Final[int] = 50
MIN_CHUNK_CHARACTERS: Final[int] = 50
TXT_ENCODINGS: Final[tuple[str, ...]] = (
    "utf-8",
    "utf-8-sig",
    "cp1256",
    "cp1252",
    "latin-1",
)


class ChunkRecord(TypedDict):
    """Serializable chunk payload returned by the chunker."""

    text: str
    source: str
    chunk_id: str


class DocumentChunker:
    """Extract raw text and convert it into overlapping LangChain-ready chunks."""

    def chunk_document(self, file_path: str | Path) -> list[ChunkRecord]:
        """Return serialized chunks for the given document path."""
        path = Path(file_path)
        logger.info("Chunking document: %s", path)

        if not path.exists():
            logger.error("Document not found: %s", path)
            raise FileNotFoundError(f"Document not found: {path}")

        # The chunker always follows the same 3-step flow:
        # 1. extract raw text, 2. split it with LangChain, 3. return plain dicts.
        raw_text = self.extract_text(path)
        chunk_documents = self.split_text(raw_text=raw_text, source=path.name)
        logger.info("Created %s chunks for %s", len(chunk_documents), path.name)
        return [
            {
                "text": document.page_content,
                "source": str(document.metadata["source"]),
                "chunk_id": str(document.metadata["chunk_id"]),
            }
            for document in chunk_documents
        ]

    def extract_text(self, file_path: str | Path) -> str:
        """Extract text from a PDF, DOCX, or TXT file."""
        path = Path(file_path)
        suffix = path.suffix.lower()

        # Route extraction to the reader that matches the source file type.
        if suffix == ".pdf":
            return self._extract_pdf_text(path)
        if suffix == ".docx":
            return self._extract_docx_text(path)
        if suffix == ".txt":
            return self._extract_txt_text(path)

        logger.error("Unsupported file type for chunking: %s", path.suffix)
        raise ValueError(f"Unsupported file type: {path.suffix}")

    def split_text(
        self,
        raw_text: str,
        source: str,
        chunk_size: int = CHUNK_SIZE_WORDS,
        overlap: int = CHUNK_OVERLAP_WORDS,
    ) -> list[Document]:
        """Split text into overlapping word chunks represented as LangChain documents."""
        if chunk_size <= 0:
            raise ValueError("chunk_size must be greater than 0")
        if overlap < 0:
            raise ValueError("overlap must be greater than or equal to 0")
        if overlap >= chunk_size:
            raise ValueError("overlap must be smaller than chunk_size")

        normalized_text = self._normalize_text(raw_text)
        if not normalized_text:
            logger.warning("No usable text extracted from source: %s", source)
            return []

        if not normalized_text.split():
            logger.warning("No tokenizable text extracted from source: %s", source)
            return []

        # Keep LangChain, but measure size in words to match the project spec.
        text_splitter = self._build_text_splitter(
            chunk_size=chunk_size,
            overlap=overlap,
        )
        split_chunks = text_splitter.split_text(normalized_text)

        chunk_documents: list[Document] = []
        for chunk_index, chunk_text in enumerate(split_chunks, start=1):
            chunk_text = chunk_text.strip()
            if len(chunk_text) < MIN_CHUNK_CHARACTERS:
                logger.debug(
                    "Discarding short chunk %s from %s (%s chars)",
                    chunk_index,
                    source,
                    len(chunk_text),
                )
                continue

            chunk_id = self._build_chunk_id(source=source, chunk_index=chunk_index)
            chunk_documents.append(
                Document(
                    page_content=chunk_text,
                    metadata={
                        "source": source,
                        "chunk_id": chunk_id,
                    },
                )
            )

        return chunk_documents

    def _extract_pdf_text(self, file_path: Path) -> str:
        """Extract text from a PDF using pypdf."""
        logger.info("Extracting PDF text from %s", file_path)
        try:
            from pypdf import PdfReader
        except ImportError as exc:
            logger.exception("pypdf is required to process PDF documents")
            raise ImportError("pypdf is required to process PDF documents") from exc

        try:
            reader = PdfReader(str(file_path))
            page_texts: list[str] = []
            for page_number, page in enumerate(reader.pages, start=1):
                # `extract_text()` may return None on scanned or poorly structured PDFs.
                extracted_text = page.extract_text() or ""
                if not extracted_text.strip():
                    logger.debug(
                        "No extractable text found on page %s of %s",
                        page_number,
                        file_path.name,
                    )
                page_texts.append(extracted_text)
            return "\n".join(page_texts)
        except Exception as exc:
            logger.exception("Failed to extract PDF text from %s", file_path)
            raise ValueError(f"Failed to extract PDF text from {file_path}") from exc

    def _extract_docx_text(self, file_path: Path) -> str:
        """Extract text from a DOCX using python-docx."""
        logger.info("Extracting DOCX text from %s", file_path)
        try:
            from docx import Document as DocxDocument
        except ImportError as exc:
            logger.exception("python-docx is required to process DOCX documents")
            raise ImportError("python-docx is required to process DOCX documents") from exc

        try:
            document = DocxDocument(str(file_path))
            return "\n".join(paragraph.text for paragraph in document.paragraphs)
        except Exception as exc:
            logger.exception("Failed to extract DOCX text from %s", file_path)
            raise ValueError(f"Failed to extract DOCX text from {file_path}") from exc

    def _extract_txt_text(self, file_path: Path) -> str:
        """Extract text from a TXT file with multiple encoding fallbacks."""
        logger.info("Extracting TXT text from %s", file_path)
        for encoding in TXT_ENCODINGS:
            try:
                return file_path.read_text(encoding=encoding)
            except UnicodeDecodeError:
                # Moroccan source files can mix French accents and Arabic characters,
                # so we try a short fallback list before using replacement mode.
                logger.warning(
                    "Failed to decode %s with %s, trying next encoding",
                    file_path.name,
                    encoding,
                )
            except OSError as exc:
                logger.exception("Failed to read TXT file %s", file_path)
                raise ValueError(f"Failed to read TXT file {file_path}") from exc

        logger.warning(
            "Falling back to utf-8 replacement mode for %s after encoding failures",
            file_path.name,
        )
        try:
            return file_path.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            logger.exception("Failed to read TXT file %s with replacement mode", file_path)
            raise ValueError(f"Failed to read TXT file {file_path}") from exc

    def _normalize_text(self, raw_text: str) -> str:
        """Normalize whitespace while preserving multilingual text."""
        # Some PDF font mappings yield lone UTF-16 surrogates, which cannot be
        # encoded as UTF-8 by the embedding tokenizer or Chroma.
        normalized, invalid_count = re.subn(r"[\ud800-\udfff]", "\ufffd", raw_text)
        if invalid_count:
            logger.warning("Replaced %s invalid Unicode code units in extracted text", invalid_count)
        normalized = normalized.replace("\r\n", "\n").replace("\r", "\n")
        normalized = re.sub(r"\n{2,}", "\n", normalized)
        normalized = re.sub(r"[^\S\n]+", " ", normalized)
        return normalized.strip()

    def _build_text_splitter(
        self,
        chunk_size: int,
        overlap: int,
    ) -> RecursiveCharacterTextSplitter:
        """Create the LangChain splitter configured for word-based chunking."""
        # Separators go from coarse to fine so LangChain prefers cleaner boundaries
        # before falling back to splitting on spaces or characters.
        return RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=overlap,
            length_function=self._word_count,
            separators=["\n\n", "\n", " ", ""],
        )

    def _word_count(self, text: str) -> int:
        """Count words so LangChain chunking follows the project specification."""
        return len(text.split())

    def _build_chunk_id(self, source: str, chunk_index: int) -> str:
        """Build a stable chunk identifier from the source filename."""
        source_stem = Path(source).stem
        normalized_stem = re.sub(r"[^A-Za-z0-9_-]+", "_", source_stem).strip("_")
        if not normalized_stem:
            normalized_stem = "document"
        return f"{normalized_stem}_chunk_{chunk_index:04d}"


def chunk_document(file_path: str | Path) -> list[ChunkRecord]:
    """Convenience function for chunking a document into serialized records."""
    return DocumentChunker().chunk_document(file_path)



