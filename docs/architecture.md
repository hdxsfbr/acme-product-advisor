# Architecture

The buyer and admin experiences use a shared FastAPI service. PostgreSQL is the system of record and
pgvector stores embeddings. Redis/RQ is available for moving ingestion and other slow jobs out of the
request path.

```mermaid
flowchart LR
  Buyer --> Web[Next.js web]
  Sales --> Web
  Web --> API[FastAPI]
  API --> PG[(PostgreSQL + pgvector)]
  API --> LLM[OpenAI-compatible or mock LLM]
  Worker[RQ worker] --> Redis[(Redis)]
  Worker --> PG
  Ingest[Acme public-site ingestion] --> PG
  Evals[Deterministic eval runner] --> API
```

PostgreSQL retrieval creates a GIN full-text index and an HNSW pgvector cosine index. Each query builds
bounded full-text, vector, and structured-metadata candidate sets inside PostgreSQL, then reranks their
union using:

- PostgreSQL full-text relevance
- pgvector cosine similarity
- exact model identifier matches
- structured product name, category, applications, and specification matches

Only the ranked top-k rows are returned to Python. Score thresholds determine confidence, and low-confidence
results are not sent to the LLM. SQLite tests use a bounded deterministic fallback. In production, add
Alembic migrations, authentication/RBAC, rate limits, PII retention controls, observability, and a proper
background ingestion schedule.

Model-level ingestion is deliberately conservative. Recognized authoritative product pages are parsed into
normalized `Product` records and linked to their source document/chunks. Unrecognized pages remain
retrievable documents without creating potentially incorrect structured products.
