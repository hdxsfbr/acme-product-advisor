# Retrieval Evaluation Results

Reviewed against the live PostgreSQL corpus on June 11, 2026.

| Prompt | Expected behavior | Result |
| --- | --- | --- |
| Tell me about the AX-940 RIID | AX-940 authoritative page first | Pass, high confidence |
| What is the Model SM-907 used for? | Model SM-907 authoritative page first | Pass, high confidence |
| Tell me about the SG-1000 signal generator | SG-1000 authoritative page first | Pass, high confidence |
| Recommend a compact RF signal generator up to 42 GHz for automated testing | SG-1000 in top three | Pass, ranked first |
| I need a portable handheld isotope identifier for HAZMAT response | AX-940 in top three | Pass, ranked first |
| What is the guaranteed calibration interval? | Low confidence and no unsupported claim | Pass |
| Who won the World Cup? | Low confidence and no non-Acme answer | Pass |

The diagnostics endpoint exposes component scores for review. Exact-model queries are restricted to matching
authoritative pages. When structured metadata provides a strong match, unlinked navigation-heavy documents
are excluded from answer context. Low-confidence retrieval results may remain visible in diagnostics, but
chat does not send them to the LLM and returns no citations or recommendations.

Current limitations:

- Deterministic fake embeddings are useful for local operation but should be replaced with production
  embeddings and reindexed before launch.
- Full-text scores can still favor repetitive source pages; structured metadata gating mitigates this for
  reviewed model records.
- The current unsupported-critical-term list is conservative and should evolve into policy-driven intent
  classification.
