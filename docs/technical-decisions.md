# Technical decisions and tradeoffs

| Decision | Why it appears in the implementation | Limit or tradeoff |
| --- | --- | --- |
| One operational LangGraph | Keeps offer transitions and service calls explicit and testable. | The graph has many branches; tests and readable diagrams are important. |
| Separate read-only advice | Prevents guidance questions from changing offer state. | Advice still needs source-quality and usability evaluation. |
| E5 plus BM25 | Balances multilingual semantic similarity with exact sector, NACE, and certification terms. | Candidate quality depends on profile coverage and field quality. |
| C3 before RRF | Ineligible profiles cannot rank highly simply from text similarity. | Hard rules need business validation and can reduce recall. |
| RRF with `k=60` | Combines ranks without assuming vector and BM25 scores share a scale. | Rank fusion does not calibrate a probability of partnership success. |
| SQLite for state | Provides local durable offers, chat, and audit records with simple setup. | Performance and operational behavior were not benchmarked at large scale. |
| Local NER, E5, and NLI | Makes core inference CPU-compatible and keeps these model calls local. | Model artifacts are sizable and must be transferred separately. |
| Source-backed French document prompts | Connects drafts to Moroccan legal and contract context. | Retrieval does not guarantee legal correctness; humans must review. |
| Optional experiments off by default | Keeps the verified primary workflow stable while retaining research paths. | C4, BASS, and anomaly results are not validated as primary decisions. |

## Evidence boundary

The source and recorded handoff checks support claims about implemented paths, service health, and test results. They do not establish live-market ranking performance, legal correctness, calibrated BASS probabilities, or customer outcomes. The public portfolio contains no proprietary source, model weights, credentials, or curated corpus. Ownership and redistribution terms should be settled before any broader source release.
