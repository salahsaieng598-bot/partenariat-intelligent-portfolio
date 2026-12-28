# LangGraph implementation

The operational assistant in `services/dialogue-service/pipeline/dialogue_service.py` compiles a `StateGraph(DialogueGraphState)` once per `DialogueService` instance. `process_turn()` invokes it with a session ID, optional offer ID, message, and form payload. The graph manages one turn; a separate state manager persists data between turns.

## State and memory

`DialogueGraphState` is a `TypedDict` containing input, session snapshot, normalized fields, validated entities, current intent, completeness results, NLI and contract signals, proposed actions, downstream payloads/results, reply, and alerts. `load_session` hydrates it from `StateManagerProtocol`; `persist_session` writes the final snapshot. Production state uses `SQLiteStateManager`, while tests can inject `InMemoryStateManager`. The graph is compiled without a LangGraph checkpointer, so conversation memory is supplied by the state manager and SQLite chat records.

## Nodes and conditional routes

```mermaid
flowchart TD
    Start([START]) --> Load[load_session]
    Load --> Normalize[normalize_turn]
    Normalize --> Route[route_intent]
    Route -->|advisory_legal or unknown| Advisory[prepare_advisory]
    Route -->|assistant_meta| Meta[prepare_meta]
    Route -->|offer_building or mixed| Merge[merge_turn]
    Route -->|confirm_yes or launch_matching| Confirm[finalize_confirmation]
    Route -->|generate_doc| Document[prepare_doc_action]
    Route -->|confirm_no or modify_offer| Reject[reject_confirmation]
    Merge --> Complete[evaluate_completeness]
    Complete -->|ready| NLI[validate_nli]
    Complete -->|incomplete| Signals[detect_contract_signals]
    NLI --> Signals
    Signals --> Decide[decide_state]
    Decide --> Downstream[prepare_downstream]
    Confirm --> Downstream
    Document --> Downstream
    Reject --> Downstream
    Advisory --> Response[generate_response]
    Meta --> Response
    Downstream --> Response
    Response --> Persist[persist_session]
    Persist --> End([END])
```

`_route_after_intent` returns the classified mode; `_route_after_completeness` sends complete offers through NLI and incomplete ones directly to contract-signal detection. The graph also handles explicit confirmation and rejection paths. This structure makes the allowed side effects visible: specialist services are called from `prepare_downstream` only when the state carries the relevant flags.

## Decisions and tools

`IntentRouter` classifies a request; `SlotFiller` merges extracted and explicit field values; completeness logic identifies blocking fields. NLI and NDA/exclusivity checks add warnings or signals. `prepare_downstream` calls typed NER, Matching, or DocGen HTTP clients as indicated by graph state, then records results or alerts. This is controlled service invocation rather than unrestricted LLM tool calling. The response node renders a French reply from the decided state. Failed downstream work is surfaced as an alert; the response path avoids claiming a document exists when DocGen returned no result.

## Turn-to-turn loop

Each new user message starts at `START`, loads the previous SQLite-backed snapshot, and runs the graph again. A pending question or confirmation can therefore be resolved on a later turn. The human remains responsible for confirming actions and reviewing output; there is no autonomous cross-turn loop that silently launches business actions.
