# Acme Product Advisor

A production-minded full-stack AI sales assistant for Acme Instruments product discovery and qualified
lead generation. It combines a technical buyer chat, citations, transparent recommendations, comparison,
lead capture, sales intelligence, ingestion, and evals.

See [architecture](docs/architecture.md), [product brief](docs/product.md), [pitch](docs/acme-pitch.md),
[demo script](docs/demo-script.md), and [implementation plan](docs/implementation-plan.md).

## Local setup

```bash
cp .env.example .env
docker compose up --build
docker compose exec api python -m app.ingest.seed_minimal_catalog
```

Open `http://localhost:3000`; API docs are at `http://localhost:8000/docs`.

## Commands

```bash
# Seed a verified-safe family-level starter catalog
docker compose exec api python -m app.ingest.seed_minimal_catalog

# Public-site ingestion (start small, then increase)
docker compose exec api python -m app.ingest.ingest_public_site --max-pages 10 --delay 0.5
docker compose exec api python -m app.ingest.ingest_public_site --max-pages 5 --dry-run

# Refresh an authoritative model page and its structured product record
docker compose exec -e INGESTION_SEED_URLS=https://www.acme-instruments.example/ax-940/ \
  api python -m app.ingest.ingest_public_site --max-pages 1 --delay 0

# Deterministic evaluation suite
docker compose exec api python -m app.evals.run

# Verification
docker compose exec api pytest
docker compose exec web npm run typecheck
```

## Main workflows

Buyer chat uses retrieved catalog chunks to answer with citations and only recommends products when context
supports it. Recommendation combines rule-based requirement extraction with product metadata. Comparison
is transparent about undocumented specs. Lead capture summarizes the conversation and scores leads:
`hot` requires company, clear product/application, and a near-term timeline; `warm` has clear intent but a
vague timeline; `cold` is incomplete or exploratory.

## RAG design

The LLM and embedding clients are abstracted. `MOCK_LLM=true` uses deterministic embeddings and a grounded
mock answer path with no API key. PostgreSQL retrieval uses bounded indexed candidate sets from full-text
search and pgvector cosine similarity, then reranks them with exact-model and structured-product metadata
scores. SQLite tests use a bounded deterministic fallback.

Inspect retrieval decisions without generating an answer:

```bash
curl -sS -X POST http://localhost:8000/api/retrieval/debug \
  -H 'content-type: application/json' \
  -d '{"query":"Tell me about the AX-940 RIID","limit":5}'
```

The response includes total, full-text, vector, exact-model, and metadata scores. Low-confidence results are
never sent to the LLM.

## Structured model ingestion

The crawler recognizes a conservative set of authoritative model pages and upserts model-level products
with normalized applications and specifications. It links each matching document and chunk to the product,
making exact-model retrieval, recommendations, product detail, and comparison useful. The current
structured set includes AX-940, Model SM-907, and SG-1000. Add further reviewed model definitions in
`apps/api/app/ingest/structured_products.py`; unrecognized pages remain searchable documents but do not
create speculative product records.

## Known limitations and future work

The curated seed is family-level and intentionally avoids unsupported model specifications. Live public
site ingestion is best-effort HTML parsing and needs content-owner review, robots/terms review, PDF
extraction, structured product parsing, and scheduled RQ jobs. Admin routes do not yet have authentication.
See the implementation plan for hardening, CRM, analytics, deployment, and LLM-judged eval work.

## Verification performed

The initial implementation was verified with `pytest` (3 passing API workflow tests), `ruff check app tests`,
`npm run typecheck`, `npm run build`, the minimal catalog seed, and 25 deterministic evals. A browser smoke
test covered buyer chat, citations, recommendation cards, lead CTA, and the admin dashboard. Compose config
parses successfully. Docker image builds were not run because the verification host's Docker daemon was not
available. `npm audit --omit=dev --audit-level=high` reports no high-severity issues; an upstream
Next.js/PostCSS advisory remains at moderate severity.

See [retrieval evaluation results](docs/retrieval-eval-results.md) for the current indexed hybrid retrieval
quality gate.
