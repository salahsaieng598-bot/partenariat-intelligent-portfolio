# AI engineering

The project combines narrow model-backed components with explicit application rules. An LLM does not choose arbitrary database actions or own the business state.

## Implemented model paths

| Component | Model or algorithm | Implemented role |
| --- | --- | --- |
| French NER | Fine-tuned `Jean-Baptiste/camembert-ner` | Produces entity labels and confidence scores; low-confidence entities are flagged for review. |
| Profile and corpus embeddings | `intfloat/multilingual-e5-base` | Encodes `query: ` inputs and `passage: ` texts for Chroma retrieval. |
| Lexical retrieval | BM25Okapi | Retrieves exact sector, NACE, certification, and document terms. |
| Rank fusion | RRF, `k=60` | Combines ranked retrieval channels after hard eligibility checks. |
| Document coherence | Local NLI cross-encoder | Warns about likely contradictions; does not silently discard a draft. |
| Text generation | Ollama in the local configuration, with provider-aware adapters | Phrases dialogue and generates French documents from prompts and retrieved clauses. |

The presence of an optional library or adapter does not mean every provider was exercised in the recorded verification. The local handoff used Ollama. The primary matching path is E5 + BM25 + C3 filters + RRF; experimental C4 graph enrichment is opt-in.

## Retrieval and grounding

```mermaid
flowchart LR
    Question[Business context] --> Embed[E5 query embedding]
    Question --> Terms[BM25 tokens]
    Embed --> Vector[Chroma results]
    Terms --> Lexical[BM25 results]
    Vector --> Fuse[RRF]
    Lexical --> Fuse
    Fuse --> Context[Ranked evidence]
    Context --> Prompt[Family-specific French prompt]
    Prompt --> LLM[Configured LLM]
    LLM --> NLI[NLI and source metadata]
    NLI --> Review[Human review]
```

The RAG service maps each document family to a corpus folder and retrieval type. It retrieves clauses, assembles a prompt for the chosen family, invokes the model, postprocesses the draft, and returns metadata and warnings. The prepared corpus is private because its redistribution terms need review.

## Prompt and output controls

Document prompts are split by family under `services/rag/prompts/`. The business context is French and Moroccan: amounts use MAD, geography stays Moroccan, and EBF material is marked confidential for internal use. Generated text includes generation details and source references. NLI warnings signal a revision need without pretending to make a legal decision. The operational dialogue uses `ResponseGenerator` for a French response after the graph has already decided the state and allowed actions.

## What this is not

The operational graph is a controlled stateful workflow; the advisory assistant is a separate read-only service. There is no general-purpose autonomous multi-agent planner in the verified path. Business outcomes and legal validity were not established by the test suite. See [LangGraph](langgraph.md), [data pipelines](data-pipeline.md), and [limitations](../README.md#technical-limitations).
