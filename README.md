# Partenariat Intelligent

**A human-guided AI workflow for finding business partners and drafting supporting documents in Morocco.** A French-language assistant turns a partnership need into structured requirements, retrieves candidate companies, and prepares source-backed document drafts for review.

![Home page of Partenariat Intelligent showing the partnership workflow](docs/screenshots/home-page.jpg)

*The running application's home page, captured locally.*

> **Source scope:** This repository contains the application source, tests, and synthetic matching fixtures. Trained model weights, generated indexes, runtime databases, and the curated legal corpus are distributed separately. A complete local run needs those assets and the required local services.

## At a glance

| Area | Implemented approach |
| --- | --- |
| Conversation | A compiled LangGraph `StateGraph` routes offer turns through intent detection, field collection, checks, optional service calls, response generation, and persistence. |
| Matching | Multilingual E5 vector retrieval and BM25 lexical retrieval, eligibility rules, then reciprocal rank fusion (RRF). |
| Documents | Hybrid retrieval over Moroccan legal and contract material, French prompts, configurable LLM invocation, source references, and NLI coherence warnings. |
| Application | React/TypeScript interface, five FastAPI services, and SQLite-backed business and conversation state. |

## Problem and objectives

Finding a suitable partner takes more than keyword search. A company needs to express its requirements, compare candidates against constraints, understand why a match appeared, and prepare documents without treating machine output as a legal or commercial decision.

The prototype makes that sequence inspectable: collect a complete offer, extract French business entities, rank eligible profiles, explain results, and produce drafts with traceable source material. Users confirm business actions and review generated documents.

## Key features and screenshots

- **Offer workspace:** guided questions, editable fields, explicit matching and document actions, and persisted history.
- **Advisory assistant:** read-only business and legal guidance based on retrieved passages; it cannot alter offers.
- **Matching view:** ranked candidates with source ranks, eligibility checks, and optional priority explanations.
- **Document workspace:** EBF, RFP, NDA, letters of intent, and other families, with human review before use.
- **Business workflow:** authenticated enterprise profiles, offers, marketplace listings, applications, and matching history.

![Marketplace showing three published partnership offers with Apply actions](docs/screenshots/marketplace-offers.jpg)

*The Marché page lists three synthetic partnership offers and shows how candidates can open an announcement or apply.*

![Published fruit distribution partnership offer with an Apply button](docs/screenshots/marketplace-offer-detail.jpg)

*A published offer shows its public description, target zone, and application action.*

![Application form for a partnership offer](docs/screenshots/marketplace-apply.jpg)

*The application page presents the offer context and a structured candidate form. No application was submitted for this capture.*

![Offer workspace with a guided conversation and offer summary](docs/screenshots/offer-workspace.png)

*Offer workspace capture from the project's prototype presentation.*

![Advisory assistant in the local prototype](docs/screenshots/advisory-chat.png)

*Advisory-chat capture from the project's prototype presentation. The read-only role is visible in the interface.*

The home and marketplace images are fresh captures of the running application with synthetic demonstration accounts and offers. The offer-workspace and advisory-chat images are archived presentation captures.

## System architecture

```mermaid
flowchart LR
    User[Business user] --> Web[React and TypeScript UI]
    Web --> Dialogue[Dialogue FastAPI service]
    Dialogue --> State[(SQLite business and chat state)]
    Dialogue --> NER[French NER service]
    Dialogue --> Match[Matching service]
    Dialogue --> Doc[RAG document service]
    Dialogue -. optional .-> BASS[BASS shadow scoring]
    Match --> Profiles[(Chroma profiles and BM25 index)]
    Doc --> Corpus[(Chroma corpus and BM25 index)]
    Doc --> LLM[Configured LLM provider]
```

Dialogue owns the authenticated workflow and calls specialized services through HTTP clients. Matching and document retrieval maintain separate indexes. [Architecture details](docs/architecture.md) include storage boundaries and a data-model diagram.

## AI engineering and LangGraph

The operational assistant is **one controlled LangGraph workflow**, not a free-form multi-agent system. Its nodes decide whether to collect more information, validate the offer, request NER and Matching, prepare a document action, or answer without changing business state. The advisory assistant follows a separate read-only service path. The LLM helps phrase responses and drafts; application code controls state transitions and side effects.

```mermaid
flowchart LR
    Turn[User turn] --> Load[Load session]
    Load --> Intent[Normalize and route intent]
    Intent -->|offer| Fields[Merge fields and check completeness]
    Intent -->|advice| Advice[Prepare read-only answer]
    Intent -->|explicit action| Confirm[Validate requested action]
    Fields --> Checks[NLI and contract signals]
    Checks --> Services[Optional NER Matching DocGen]
    Confirm --> Services
    Advice --> Reply[Generate French response]
    Services --> Reply
    Reply --> Save[Persist turn]
```

See [LangGraph implementation](docs/langgraph.md), [chatbot architecture](docs/chatbot.md), and [AI engineering](docs/ai-engineering.md) for the exact branches, memory boundary, prompts, and safeguards.

## Data flow and processing

1. A French description and form values become validated dialogue fields.
2. For an authorized matching action, Dialogue calls local NER and converts partner requirements into the Matching input contract.
3. Matching retrieves up to 50 candidates from each of E5/Chroma and BM25, removes candidates failing hard rules, and fuses surviving ranks with RRF (`k=60`). The requester is excluded from its own results.
4. For a document action, RAG retrieves clauses, builds a document-family prompt, invokes the configured LLM, and returns source metadata plus non-blocking coherence warnings.

See [data pipelines](docs/data-pipeline.md) and [workflows](docs/workflows.md) for failure behavior and handoffs.

## Technology stack

| Technology | Purpose | Implementation in this project |
| --- | --- | --- |
| Python, FastAPI, Pydantic | Service APIs and contracts | Dialogue, NER, Matching, DocGen, and optional Scoring APIs. |
| LangGraph | Controlled orchestration | Compiled `StateGraph` with typed turn state, nodes, conditional branches, and explicit service-call paths. |
| LangChain | LLM integration | Document generator builds prompts from retrieved clauses and selects a configured provider. |
| CamemBERT / Transformers | French entity extraction | Locally fine-tuned model recognizes sector, NACE, zone, certification, and contract entities. |
| Sentence Transformers / multilingual E5 | Semantic retrieval | `intfloat/multilingual-e5-base` embeds profiles and document passages with query/passage prefixes. |
| ChromaDB | Persistent vector search | Separate local profile and document collections. |
| BM25 and RRF | Lexical search and rank fusion | BM25 retrieves terms and chunks; RRF combines eligible ranked results. |
| NLI cross-encoder | Coherence checks | Local model flags possible clause contradictions as warnings. |
| SQLite | Persistence | Accounts, enterprises, offers, submissions, matching runs, and chat messages. |
| Ollama / provider adapters | Text generation | Local configuration uses Ollama; source also supports configured alternatives. |
| React, TypeScript, Vite | Browser interface | Authenticated offer, matching, advisory, document, and marketplace workspaces. |

## Repository structure

The source tree contains [`services/dialogue-service/`](services/dialogue-service/), [`services/nlp-service/`](services/nlp-service/), [`services/matching-service/`](services/matching-service/), [`services/rag/`](services/rag/), [`services/scoring-service/`](services/scoring-service/), [`api/routes/`](api/routes/), [`data/matching/`](data/matching/), and [`tests/`](tests/). The [source map](docs/architecture.md#source-map) identifies key implementation files.

## Installation and local execution

For a frontend preview, install Node 22 and npm, then run `npm ci` and `npm run dev` from `services/dialogue-service/frontend/`. Open `http://127.0.0.1:5173/` to see the landing page. Authenticated workspaces need the Dialogue API and a local account.

For a complete Windows run, the verified setup uses Python 3.13, Node 22, npm, Ollama, and the separately supplied runtime assets. From the source root, `setup.ps1` installs dependencies, builds the frontend, starts services, indexes the supplied fixtures and corpus, and performs functional checks. `start.ps1`, `status.ps1`, `verify.ps1`, and `stop.ps1` support later local sessions. After successful setup, the app is at `http://127.0.0.1:8000/`. The runtime package is not part of this repository.

## Testing and validation

The source-only review copy passed **546 Python tests and 11 subtests**, with 3 tests skipped. The complete handoff snapshot, with its separate assets, passed 549 tests and 11 subtests. The frontend build passed after dependency updates; `npm audit` reported zero vulnerabilities. The build still reports a non-blocking bundle-size warning. The complete handoff also recorded healthy checks for five APIs, NER inference, matching retrieval, hybrid RAG search, and a source-backed NDA draft with NLI validation. Those are prototype checks, not measured real-world matching quality. The home, marketplace, offer detail, and application form were checked in a local browser during source review.

## Engineering challenges and solutions

The key design choice was to constrain business actions in the state graph while using language models for phrasing and drafting. Matching combines semantic and exact-term retrieval but applies eligibility rules before fusion. Document generation keeps source references and surfaces coherence problems for review. [Technical decisions](docs/technical-decisions.md) explains tradeoffs.

## Technical limitations

The matching demonstration uses **55 synthetic profiles**; ranking has not been validated on a large live business dataset. Optional graph ranking, BASS shadow scoring, and anomaly screening are experimental and disabled in the example configuration. Generated legal text needs qualified review. Model weights and the curated corpus are kept outside this source repository; full local execution requires the separate runtime assets.

## Future improvements

- Evaluate candidate ranking on consented, representative partner data and task-level feedback.
- Measure dialogue recovery and completion across realistic French business scenarios.
- Test source attribution and human review outcomes for each document family.
- Revisit optional graph and scoring layers after separate reproducible evaluation.

## Technical reading

[Architecture](docs/architecture.md) · [AI engineering](docs/ai-engineering.md) · [LangGraph](docs/langgraph.md) · [Chatbot](docs/chatbot.md) · [Workflows](docs/workflows.md) · [Data pipelines](docs/data-pipeline.md) · [Technical decisions](docs/technical-decisions.md)

**Résumé en français :** Prototype d'aide à la recherche de partenaires pour les entreprises marocaines. Un assistant opérationnel LangGraph structure l'offre et contrôle les actions; un assistant conseil séparé reste en lecture seule. Recherche hybride, filtres d'éligibilité et génération documentaire avec sources soutiennent une décision humaine.
