# Data pipelines

## French entity extraction

`services/nlp-service/pipeline/ner_fr.py` loads a local fine-tuned CamemBERT model. Its API returns normalized entities with scores and flags items below the 0.70 confidence threshold rather than silently dropping them. The matching handoff consumes partner-relevant fields such as sector, NACE, certification, zone, and size. Model inference runs locally on CPU.

## Candidate retrieval

```mermaid
flowchart TD
    Fixtures[Profile fixtures or validated DB profiles] --> Index[MatchingIndexer]
    Index --> Chroma[(Chroma profiles collection)]
    Index --> BM25[(BM25 profile index)]
    Offer[NER and partner requirements] --> C1[C1 E5 vector top 50]
    Offer --> C2[C2 BM25 lexical top 50]
    Chroma --> C1
    BM25 --> C2
    C1 --> Pool[Candidate union]
    C2 --> Pool
    Pool --> C3[C3 hard filters and self-exclusion]
    C3 --> Fusion[RRF k 60]
    Fusion --> Shortlist[Ranked profile IDs and ranks]
```

`MatchingService.match()` validates the NER contract, runs C1 and C2, applies C3 to their candidate pool, excludes the requester, and fuses surviving ranks. The default handoff fixture has 55 synthetic profiles. The output includes source candidate counts, post-filter count, final count, ranks, score, timing metadata, and optional priority signals. There is no claim that the fixture represents a live market.

## Document corpus and RAG

`RAGService.index_documents()` maps each document family to a local corpus folder. `chunker.py` extracts and chunks text with source metadata. `indexer.py` embeds passages into Chroma and builds BM25 data. `retriever.py` searches both channels and fuses ranks. `generator.py` selects a family-specific prompt and configured LLM provider. `validator.py` checks coherence; `rag_service.py` returns the draft, retrieval provenance, and warnings. `pdf_exporter.py` formats requested PDFs.

```mermaid
flowchart LR
    Corpus[Local French and Moroccan corpus] --> Extract[Extract and chunk]
    Extract --> Index[Embed and index]
    Index --> Chroma[(Chroma)]
    Index --> BM25[(BM25)]
    Context[Offer and document type] --> Search[Hybrid search]
    Chroma --> Search
    BM25 --> Search
    Search --> Prompt[Family-specific prompt]
    Context --> Prompt
    Prompt --> Model[Configured LLM]
    Model --> Check[NLI and provenance]
    Check --> Draft[Reviewable draft]
```

The curated legal and contract corpus, model artifacts, and indexes are outside this public portfolio. Generated text is decision support and requires human legal review.
