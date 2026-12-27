# Partenariat Intelligent

**AI-assisted partnership discovery for Moroccan businesses**

I built a working prototype that helps a business describe a partnership need, find relevant candidate companies, and draft supporting documents. It is designed as decision support: people review the matches and generated legal drafts before making any decision.

## What the prototype does

1. Extracts business entities from French partnership descriptions, including sector, location, certifications, and company size.
2. Retrieves candidate company profiles with multilingual semantic search and lexical search, then applies eligibility rules and rank fusion.
3. Provides a guided dialogue, explanations, and a browser interface for the partnership workflow.
4. Retrieves Moroccan legal and contract material to support French document drafts, with source traceability and coherence warnings.

```mermaid
flowchart LR
    A[Partnership need] --> B[French entity extraction]
    B --> C[Hybrid candidate retrieval]
    C --> D[Eligibility rules and ranking]
    D --> E[Review in the web app]
    E --> F[Source-backed document drafts]
    F --> G[Human decision]
```

## My engineering work

- Implemented five local FastAPI services and a React/TypeScript frontend.
- Built CPU-compatible local inference with multilingual E5 embeddings, a fine-tuned French NER model, and NLI checks.
- Used ChromaDB, BM25, and reciprocal rank fusion for retrieval; kept model and provider paths configurable.
- Added reproducible setup, service health checks, automated tests, and a versioned private handoff for the company.

## Verified prototype status

The handoff was tested in a fresh Windows environment: **549 automated tests passed**, the frontend production build completed, and functional checks covered entity extraction, matching, document retrieval, and an NLI-checked NDA draft. The Matching fixture contains **55 synthetic company profiles**. These numbers describe a prototype validation run, not live business performance.

## Technology

Python, FastAPI, Pydantic, PyTorch, Sentence Transformers, ChromaDB, BM25, Ollama, React, TypeScript, Vite, and PowerShell.

## Availability

This repository is a public project overview. The implementation, trained models, and document corpus are part of a separate private company handoff. A technical walkthrough or source review can be arranged with the relevant permission.

---

**Résumé en français :** Prototype d'aide à la recherche de partenaires pour les entreprises marocaines. Il combine extraction d'entités, recherche hybride, règles d'éligibilité, interface web et génération de documents en français avec sources traçables. Les résultats sont soumis à une validation humaine.
