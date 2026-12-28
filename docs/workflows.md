# Business workflows

## From need to candidate shortlist

```mermaid
flowchart LR
    Need[French partnership need] --> Collect[Guided offer collection]
    Collect --> Ready{Required fields ready?}
    Ready -->|No| Ask[Ask for missing field]
    Ask --> Collect
    Ready -->|Yes| Confirm[User launches Matching]
    Confirm --> NER[French NER]
    NER --> Retrieval[E5 and BM25 retrieval]
    Retrieval --> Rules[C3 eligibility rules]
    Rules --> RRF[RRF shortlist]
    RRF --> Review[Human reviews candidates]
```

The operational assistant records the offer and only prepares downstream work when the current state permits it. NER extracts sector, NACE, certification, zone, size, and related entities. Matching's C3 rules remove ineligible candidates; RRF orders survivors. The requester's own enterprise is excluded. Priority phrases can enrich the two retrieval queries but do not become hard filters.

## From offer to draft document

An explicit document request chooses a document family and builds context from the persisted offer, counterparty where relevant, and contract signals. RAG retrieves local clauses for that family, assembles a French prompt, generates text, and applies postprocessing and NLI checks. An NDA is proposed where confidentiality signals warrant it. Drafts and warnings return to the user for review; document generation does not make the partnership decision.

## Marketplace and applications

The product layer keeps enterprise profiles, offers, published listings, applications, documents, and matching runs in SQLite. Authenticated routes check ownership before reading or changing offer-related records. The React routes include offer management, marketplace browsing, application submission, received applications, matching, and documents. These screens are part of the working prototype, but the public portfolio does not expose business records or the private API implementation.

## Optional experiments

C4 graph enrichment can add a third ranking signal after C3 filtering when enabled. BASS produces an expert-estimate shadow score rather than a calibrated probability or primary rank. Submission anomaly screening is also opt-in. The example configuration leaves these experimental layers off.
