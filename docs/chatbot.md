# Chatbot architecture

The interface presents two assistant roles with different authority. Both are visible through the React `ChatDock`, but they use different backend paths.

## Operational assistant

An authenticated user sends a message or form update for an offer. The Dialogue API verifies the account and offer context, then `DialogueService.process_turn()` runs the LangGraph workflow. The response includes the French reply, current state, missing fields, possible actions, and any NER, Matching, or DocGen results. `ResponseGenerator` receives the graph's decided state and can use a configured LLM client; it cannot independently authorize a database change.

## Advisory assistant

`AdvisoryService.process_turn()` handles read-only business and legal questions. `AdvisoryRetriever` loads reviewed local documents, chunks them, caches passages, and can fall back to seed guidance when relevant corpus material is unavailable. Its response is explanatory and source-oriented. The advisory path does not publish offers, run Matching, or generate offer documents.

```mermaid
sequenceDiagram
    actor User
    participant UI as React chat
    participant API as Dialogue API
    participant Graph as Operational LangGraph
    participant Store as SQLite state
    participant Services as NER / Matching / DocGen
    User->>UI: Message about an offer
    UI->>API: Authenticated turn
    API->>Store: Check owner and load session
    API->>Graph: process_turn
    Graph->>Store: Read previous state
    opt Explicit eligible action
        Graph->>Services: Typed HTTP request
        Services-->>Graph: Result or error
    end
    Graph->>Store: Persist state and chat
    Graph-->>API: Reply, state, alerts
    API-->>UI: Render response and workspaces
```

The sequence shows the operational path. Advice uses a separate service method and retrieval cache; it does not enter the offer-mutating path. Chat history is stored in SQLite records and the session snapshot, not a LangGraph checkpointer. The interface keeps offer context bound to a specific offer rather than whichever conversation was last open.

## Failure behavior

Missing required fields lead to a follow-up question. An unavailable NER or Matching service produces an alert instead of a fabricated match. A failed document call cannot yield a success confirmation. Model responses and legal guidance remain subject to human review.
