# System architecture

This page maps the private implementation by responsibility. File paths are supplied for technical discussion; the source itself is not in this public portfolio.

## Service boundaries

```mermaid
flowchart TB
    Browser[React application] --> API[Dialogue FastAPI]
    API --> Auth[(Auth and business SQLite)]
    API --> Sessions[(Dialogue and chat SQLite)]
    API --> NER[French NER FastAPI]
    API --> Matching[Matching FastAPI]
    API --> RAG[RAG DocGen FastAPI]
    API -. optional shadow .-> Score[BASS scoring FastAPI]
    Matching --> PVector[(Profile Chroma)]
    Matching --> PLex[(Profile BM25)]
    RAG --> DVector[(Document Chroma)]
    RAG --> DLex[(Document BM25)]
    RAG --> Model[Configured text model]
```

The React app calls Dialogue for account, offer, chat, matching, document, and marketplace workflows. Dialogue delegates specialist processing through HTTP clients. Matching and RAG own distinct retrieval stores, while SQLite records business entities and conversation history. Scoring is an optional shadow path and does not replace the primary Matching rank.

## Data model

The simplified relationships below follow the tables created in `state_manager.py` and `auth_store.py`. Some ownership fields are checked in application code rather than declared as SQL foreign keys.

```mermaid
erDiagram
    BUSINESS_ENTERPRISES ||--o{ AUTH_USERS : has
    BUSINESS_ENTERPRISES ||--o{ BUSINESS_OFFERS : requests
    BUSINESS_ENTERPRISES ||--o{ BUSINESS_SUBMISSIONS : applies
    BUSINESS_OFFERS ||--o{ BUSINESS_DOCUMENTS : contains
    BUSINESS_OFFERS ||--o{ BUSINESS_SUBMISSIONS : receives
    BUSINESS_OFFERS ||--o{ MATCHING_RUNS : evaluated_by
    MATCHING_RUNS ||--o{ MATCHING_RUN_CANDIDATES : lists
    MATCHING_RUNS ||--o{ BASS_SHADOW_RESULTS : records
    DIALOGUE_SESSIONS ||--o{ CHAT_MESSAGES : contains
    BUSINESS_ENTERPRISES ||--o{ BUSINESS_ENTERPRISE_RELATIONSHIPS : source
```

The diagram is a conceptual subset: it omits many columns and does not imply every line is a database-enforced foreign key. Chroma and BM25 indexes are search structures, not substitutes for SQLite business records.

## Source map

| Concern | Main private source path |
| --- | --- |
| Frontend routes and workspaces | `services/dialogue-service/frontend/src/app/App.tsx`, `pages/`, `components/` |
| Dialogue API and ownership checks | `services/dialogue-service/main.py` |
| Operational graph | `services/dialogue-service/pipeline/dialogue_service.py` |
| Conversation and business state | `services/dialogue-service/pipeline/state_manager.py` |
| Advisory retrieval | `services/dialogue-service/pipeline/advisory_service.py`, `advisory_retriever.py` |
| Local French NER | `services/nlp-service/pipeline/ner_fr.py` |
| Candidate retrieval and fusion | `services/matching-service/pipeline/` |
| Corpus retrieval, generation, validation | `services/rag/`, `api/routes/docgen.py` |
| Optional expert-estimate scoring | `services/scoring-service/bass_pipeline/` |
| API and pipeline checks | `tests/test_dialogue/`, `tests/test_matching/`, `tests/test_rag/`, `tests/test_scoring/` |

The UI has public landing and sign-in routes; business workspaces are gated by authentication. The Dialogue API verifies ownership before exposing offer-linked sessions and resources. See [chatbot](chatbot.md) for its two assistant roles.
