# Phase 3 Runbook — Switching the RAG pipeline to real Vertex AI + Claude

Everything in this repo runs today on the deterministic mock path (`MOCK_LLM=true`). Phase 3 is the
one-time switch-on to real GCP services. After the credential-free prep, switch-on is **config + a
few `gcloud` commands + re-embed**. Estimated hands-on time once billing is live: ~30–45 min.

## 0. Prerequisites — status for project `fretboard-423808` (verified 2026-06-29)
- ✅ Billing enabled; `aiplatform` + `discoveryengine` (+ run/sqladmin/artifactregistry/secretmanager) enabled.
- ✅ **Embeddings** `gemini-embedding-001` (1536-dim) — live in `us-central1` (real call returned a vector).
- ✅ **Reranker** `semantic-ranker-default-004` — live (ranked SG-1000 0.75 vs survey-meter 0.07).
- ⚠️ **Claude** `claude-sonnet-4-6` — reachable on the **`global`** location but **quota = 0**. Before
  first use: (a) ensure the model is enabled in **Model Garden**, and (b) **request a quota increase**
  for `aiplatform.googleapis.com/global_online_prediction_requests_per_base_model`
  (base model `anthropic-claude-sonnet-4-6`) at
  https://cloud.google.com/vertex-ai/docs/generative-ai/quotas-genai — without it, generation returns
  HTTP 429 RESOURCE_EXHAUSTED. Embeddings + reranker are unaffected.
- One-time ADC fix already applied: `gcloud auth application-default set-quota-project fretboard-423808`.

For a brand-new project instead, do: create project + enable billing, `gcloud services enable …`,
enable Claude in Model Garden, and confirm model/region availability.

## 1. Enable APIs
```bash
gcloud config set project <PROJECT_ID>
gcloud services enable \
  aiplatform.googleapis.com \
  discoveryengine.googleapis.com
# (later, for deploy) run.googleapis.com sqladmin.googleapis.com \
#                     redis.googleapis.com secretmanager.googleapis.com artifactregistry.googleapis.com
```

## 2. Authenticate (local validation)
```bash
gcloud auth application-default login   # provides ADC; no service-account key needed for dev
pip install -e '.[gcp]'                 # installs google-cloud-aiplatform, -discoveryengine, anthropic[vertex]
```

## 3. Configure `.env`
```env
MOCK_LLM=false
GCP_PROJECT=<PROJECT_ID>
GCP_LOCATION=us-central1                 # embeddings + ranking
EMBEDDING_DIMENSIONS=1536                # MUST equal VERTEX_EMBEDDING_DIMENSIONS
VERTEX_EMBEDDING_MODEL=gemini-embedding-001
VERTEX_EMBEDDING_DIMENSIONS=1536
VERTEX_RERANKER_MODEL=semantic-ranker-default-004   # verify exact id in your project
ENABLE_RERANKER=true
CLAUDE_MODEL=claude-sonnet-4-6      # served via the global location (verified in this project)
CLAUDE_LOCATION=global
ENABLE_QUERY_REWRITE=true
```
> The pinned model ids in config are representative defaults — confirm the exact strings in your
> project (Model Garden / Ranking API) and set them here.

## 4. Migrate schema to the Vertex dimension
Two cases — pick one:

- **Fresh database (recommended for a new GCP deploy):** with `EMBEDDING_DIMENSIONS=1536` set, the
  Alembic baseline builds the column at 1536 directly:
  ```bash
  alembic upgrade head
  ```
- **Existing 64-dim database:** the self-guarding `0002` migration detects the mismatch and rebuilds
  the `embedding` column at 1536 (preserving `chunk_text`), then recreates the HNSW index:
  ```bash
  alembic upgrade head
  ```
  Migration `0002` is a **no-op whenever the live width already equals `EMBEDDING_DIMENSIONS`**, so
  it is safe to run on every deploy.

## 5. Populate / re-embed vectors with the real model
```bash
python -m app.ingest.seed_minimal_catalog   # fresh DB: seed the starter catalog
python -m app.ingest.reembed                     # (re)embed all chunks with Vertex; stamps model+version
```
For real catalog content, run the crawler (`python -m app.ingest.ingest_public_site ...`) instead
of / in addition to the seed. `reembed` is idempotent and re-stamps `embedding_model`/`embedding_version`.

## 6. Validate
```bash
# Real retrieval scores (vector + reranker now meaningful)
curl -sS -X POST localhost:8000/api/retrieval/debug \
  -H 'content-type: application/json' -d '{"query":"compact RF signal generator to 42 GHz","limit":5}'

# Establish the real-model eval baseline (retrieval + faithfulness/answer-relevance)
python -m app.evals.run
```
Record the `recall@k / MRR / nDCG` and `faithfulness / answer-relevance / refusal` numbers — this is
the **regression baseline** for tuning. (Under mock, faithfulness/relevance are heuristic and low;
only real-model numbers are meaningful.)

## 7. Tune (against the eval baseline)
- RRF weights + `RRF_K`/`RRF_EXACT_K` and the confidence-band cutoffs in `services/retrieval.py`.
- Reranker on/off and the blend factor.
- Re-run `python -m app.evals.run` after each change; keep changes that improve the aggregate.

## Cost guardrails
- Keep generation on **Sonnet** (Opus ≈ 5×). Embeddings are ~free; reranker ~$1–3 / 1k queries.
- Run **CI on the mock path** (free); run real-model evals on a schedule, not per-commit.
- Use Cloud Run **scale-to-zero** for the lean footprint; Cloud SQL + Memorystore are the fixed floor.

## Rollback
Set `MOCK_LLM=true` (and `ENABLE_RERANKER=false`, `ENABLE_QUERY_REWRITE=false`). The app returns to
the deterministic path immediately; no real GCP calls are made. The 1536-dim column stays valid (the
deterministic client honors `EMBEDDING_DIMENSIONS`), or set it back to 64 and re-run `alembic upgrade
head` + `reembed`.
