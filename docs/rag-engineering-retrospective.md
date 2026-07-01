# RAG Engineering Retrospective — Acme Product Advisor

*A working log of one intensive day turning a RAG demo into a SOTA, production-minded pipeline.
Written as AI-engineering interview prep: the emphasis is on **decisions, trade-offs, and lessons**,
not a changelog. Each section is something you should be able to talk through out loud.*

---

## 0. The system in one paragraph

A full-stack AI sales assistant for Acme Instruments (Acme): a technical-buyer chat that retrieves
from a product catalog, answers **with citations**, recommends products, and captures qualified
leads. Stack: **FastAPI + Next.js + Postgres/pgvector**, with an `LLMClient`/`EmbeddingClient`
abstraction and a `MOCK_LLM` switch so it runs deterministically with no API keys. The retrieval is
hybrid (full-text + vector + exact-model + metadata) with confidence gating that **refuses to answer
on weak context**.

## 1. Where it started (the review)

The scaffolding was good — hybrid retrieval, bounded candidate sets, an HNSW index, citation
plumbing, a "don't answer if unsure" gate. But the review found one disqualifying flaw and several
gaps:

- **The "embeddings" were a hash trick, not embeddings.** `DeterministicEmbeddingClient` hashed
  each token into one of 64 buckets and counted — a bag-of-words signature with **zero semantic
  meaning** ("isotope" and "radioactive" → ~0 similarity). Worse, it was hardwired in even when
  `MOCK_LLM=false`, so the "vector" half of "hybrid" retrieval was really **lexical + lexical**.
- **Fusion was an unnormalized weighted sum** across incomparable scales (`ts_rank_cd` is tiny and
  unbounded; cosine is 0–1), so the weights were arbitrary and the confidence cutoffs were magic
  numbers.
- **No cross-encoder reranker. Stateless "chat"** (retrieval ran on the raw last message; the LLM
  never saw prior turns). **Fixed-size chunking, no overlap. Heuristic evals** (no recall@k, no
  faithfulness).

**Lesson for interviews:** *the headline metric of a RAG system is retrieval quality, and the
embedding model is its backbone. A pipeline can look sophisticated (hybrid! HNSW! gating!) and still
be semantically blind. Always ask "what actually produces the vectors, and is it ever swapped in?"*

## 2. The plan & how we parallelized it

Decisions (made explicit because interviewers love "why"):
- **Keep custom pgvector** rather than a managed retrieval service (Vertex AI Search). Trade-off:
  more code to own, but we keep the confidence-gating, citation discipline, and exact-model logic
  that are the product's IP. Managed search would've meant re-implementing all of that on top.
- **Vertex embeddings + Claude**, all GCP-native (the eventual deploy target).
- **Full scope** across retrieval, evals, generation, and ingestion.

**The parallelization pattern (worth knowing cold):**
1. **Foundation commit first** — split the monolithic `services/llm.py` into `embeddings.py` /
   `generation.py` / `reranking.py` (ABCs + factories), added all config, set up Alembic, and
   **froze the public contracts** (`retrieve()` signature, `RetrievalResult`).
2. Then **4 agents in parallel, each owning a disjoint set of files** (A: retrieval/RRF/rerank, B:
   evals, C: generation/chat/streaming + frontend, D: ingestion). Each ran in its **own git
   worktree** so they couldn't clobber each other.
3. **Integration**: merged in dependency order; zero conflicts because ownership was disjoint and
   contracts were frozen.

**Lesson:** *parallelism in software is a dependency-management problem. Freeze the interfaces, split
by file ownership, and the merge is trivial. The Foundation commit is the unlock — it costs an hour
and saves the chaos of four agents editing the same files.*

## 3. The RAG stack — concepts, decisions, trade-offs

### Embeddings (the backbone)
Swapped the hash trick for a real **`VertexEmbeddingClient`** (`gemini-embedding-001`, 1536-dim),
made it swappable behind the factory, and tracked the **embedding model + version on each chunk** so
a corpus can be detected as stale and re-embedded. Changing dimension (`Vector(64)→Vector(1536)`)
invalidates every stored vector — hence a re-embed step and provenance columns.
**Trade-off:** dimension size (768/1536/3072) is quality vs. index size/cost; picked 1536 as the
middle.

### Hybrid retrieval + fusion (RRF)
Replaced the weighted sum with **Reciprocal Rank Fusion**: combine the *rankings* of each signal
(full-text, vector, exact-model, metadata) via `Σ weight / (k + rank)`. RRF is **scale-free** — it
doesn't care that text and cosine scores live on different scales, which was the core bug in the
weighted sum. **Trade-off:** RRF compresses score differences (you lose calibrated magnitudes),
which mattered later for citations (see §3-citations).

### Reranking (the precision lever)
Added a cross-encoder reranker (**Vertex AI Ranking API**) over the fused candidate set. This was the
single biggest precision win. Concrete evidence from the demo: for "pulse generator for laser
triggering," the reranker scored the right family **0.85** and every wrong one **<0.08**, while the
fused RRF score barely separated them (0.046 vs 0.038). **Lesson:** *bi-encoder embeddings retrieve;
a cross-encoder reranker is what makes the top-k actually precise. They do different jobs.*

### Chunking
Replaced fixed 1800-char slices (no overlap, cuts mid-sentence) with **structure-aware, overlapping**
chunking (sentence/heading boundaries + overlap). **Trade-off:** overlap improves boundary recall but
duplicates tokens (more storage, more embed cost).

### Confidence gating & citation precision
Two distinct ideas that are easy to conflate:
- **Confidence gating**: if the top result is too weak, return *no* context → the assistant gives a
  grounded "I don't have that" refusal instead of hallucinating. This is recall-side discipline.
- **Citation precision**: we were citing *every* retrieved chunk, so a pulse-generator question
  showed all 5 families as "Source:". Fixed by a **reranker-relevance filter** — keep the top hit
  plus anything scoring ≥0.3 — applied to both citations *and* the LLM context. Crucially it's gated
  to only fire when a *real* reranker is active (the mock's NoOp scores aren't true relevance), which
  kept the deterministic test suite green.

### Generation (history, streaming, and a reasoning-model trap)
- **History-aware**: condense follow-ups into a standalone retrieval query, and replay prior turns
  into the prompt. A "chat" that ignores its own history isn't a chat.
- **Streaming** via SSE for token-by-token UX.
- **The trap:** `gemini-2.5-flash` is a reasoning model whose *thinking tokens count against
  `max_output_tokens`*. With a 1024 cap it spent **980 tokens thinking, 40 on the answer**, and
  truncated mid-sentence (`finish_reason=MAX_TOKENS`). Fix: `thinking_budget=0` for grounded Q&A +
  headroom. **Lesson:** *know your model's token accounting; "max tokens" may not mean what you think.*

### Evaluation
Built a real harness: labeled qrels, **retrieval metrics (recall@k, MRR, nDCG)** and **generation
metrics (faithfulness, answer-relevance via LLM-as-judge)**, with the judge **degrading to heuristics
under the mock** so CI needs no credentials. The real-model baseline was **23/23, faithfulness 0.98**.
(Then reality humbled it — see §5.)

## 4. Architecture & process decisions

- **Provider abstraction earned its keep.** When Claude was blocked (§5), adding `GeminiVertexLLMClient`
  behind the same `LLMClient` interface was a drop-in — a `generation_provider` config flip, no
  pipeline changes. *This is the textbook argument for the Strategy pattern over a hardcoded SDK call.*
- **`MOCK_LLM` discipline.** Every real client (embeddings, rerank, generate) is gated and **lazily
  imports its SDK**, so the base install and CI never need GCP. 68 tests run credential-free. *Make
  the expensive/external path optional and the deterministic path the default.*
- **Migrations, not `create_all`.** Introduced Alembic. The dimension-widen migration is
  **self-guarding/idempotent**: it checks the live column dimension vs. config and no-ops when they
  match — so it's safe in `upgrade head` and can't accidentally wipe vectors on the mock path.
  *A config-dependent migration in the linear history is a footgun; make it idempotent.*

## 5. War stories (the bugs worth telling)

These are gold for "tell me about a hard bug / a time your tests lied to you" questions:

1. **The eval said 23/23, reality said otherwise.** A single real side-by-side against Acme's
   production assistant surfaced (a) the thinking-token truncation and (b) a **citation-attribution**
   problem the eval never caught. The faithfulness metric measured "is the answer supported by the
   retrieved chunks" — *not* "should this confident product recommendation carry Acme's name." **The
   gap between what you measured and what actually matters is the whole game.**
2. **Citations pointed at 404s.** Every source URL was dead. Root cause wasn't retrieval — **Acme had
   restructured their entire site** to a new `.html` scheme, and our seed used a single placeholder
   URL. Diagnosis required curling the old URLs (404) vs. the homepage (200) vs. the sitemap.
   *Bugs that look like code bugs are often data/world-state bugs.*
3. **Re-ingest needed cleanup the pipeline didn't do.** Dedup was keyed on **URL**, so re-crawling the
   new URLs *added* fresh data while the old (dead-URL) chunks stayed orphaned — nothing garbage-
   collects pages that vanished. Had to clear the catalog tables first. *Know your data lifecycle:
   "upsert by key" silently leaks rows when keys disappear.*
4. **A crawler that aborted on one bad page.** A `content_hash` UNIQUE collision poisoned the DB
   session and killed the whole run at 12/45 pages. Fix: skip duplicate-content gracefully + roll back
   on error so one bad page can't abort the batch. *Batch jobs need per-item fault isolation.*

## 6. The big lessons (RAG-specific wisdom)

- **A confident answer and a cited answer are different products.** You must choose, *per question*,
  which one you're shipping. That choice is the craft, not the embeddings.
- **Citation faithfulness ≠ retrieval.** We cited "Source: ScintaCore" on a recommendation that came from
  the model's general knowledge, not that page. A source chip is a *promise* of support; honor it.
- **AI assistants are a real legal surface.** *Moffatt v. Air Canada (2024)* held the company liable
  for its chatbot's wrong answer ("the bot is a separate entity" failed as a defense). For regulated
  gear (radiation, high-voltage, export-controlled RF), a wrong spec a customer relies on is genuine
  liability — which is **why a good production bot refuses + routes to a human.** Strict grounding is
  risk management, not timidity.
- **Helpful vs. faithful → external vs. internal.** Acme's public bot is a thin-context **sales funnel**
  (qualify the lead, hand off). The same retrieval backend is far more valuable, and far lower-risk,
  as an **internal "application-engineer copilot"** — where the audience can vet output and there's no
  external-misrepresentation exposure. The sweet spot is **"draft, don't send":** RAG drafts a cited
  reply, a human approves it. Helpfulness *plus* a liability gate.
- **Coverage vs. depth.** We have **7/7 product lines but only ~16/270 docs** ingested (deliberate
  cap). The taxonomy is complete; the datasheet-level depth isn't. Knowing *what* your index covers is
  as important as the retrieval quality over it.
- **Cost literacy.** Embeddings are nearly free (~$0.15/1M tokens); the variable cost is generation
  (and model choice is ~5× between tiers); the *fixed* cost is standing infra (Cloud SQL, Memorystore,
  min-instance Cloud Run), which we deliberately never provisioned — everything we used was
  **pay-per-call → $0 when idle.**

## 7. Likely interview questions this work lets you answer

- *"Walk me through a production RAG pipeline."* → ingest → chunk → embed (+version) → hybrid retrieve
  (BM25/FTS + vector) → **RRF fuse** → **cross-encoder rerank** → confidence-gate → generate with
  history → cite → eval loop.
- *"How do you evaluate RAG?"* → split retrieval (recall@k/MRR/nDCG vs. labeled qrels) from generation
  (faithfulness/answer-relevance via LLM-judge); and **know the limits** — metrics measure proxies, so
  pair them with real qualitative comparison.
- *"Bi-encoder vs. cross-encoder?"* → embeddings retrieve cheaply at scale; the reranker scores
  query+doc jointly for precision on the top-k. Show the 0.85-vs-0.07 separation story.
- *"Why was your fusion broken and how did you fix it?"* → unnormalized weighted sum across
  incomparable scales → RRF (scale-free, rank-based).
- *"How do you prevent hallucination in a customer-facing bot?"* → confidence gating, grounding rules
  in the system prompt, citation faithfulness, and a refuse-and-route posture in high-liability
  domains (cite Air Canada).
- *"Tell me about a time your tests passed but the system was wrong."* → the 23/23 / thinking-token /
  citation-attribution story.
- *"How would you parallelize a big change across a team/agents?"* → freeze interfaces, disjoint file
  ownership, isolated worktrees, integrate in dependency order.

## 8. Glossary (terms to have crisp)

- **Bi-encoder / embedding model** — encodes query and doc separately into vectors; cheap, ANN-able.
- **Cross-encoder / reranker** — encodes query+doc together; expensive, precise; used on top-k only.
- **RRF (Reciprocal Rank Fusion)** — `Σ weight/(k+rank)` across signals; scale-free hybrid fusion.
- **HNSW / pgvector** — approximate-nearest-neighbor index for vector search in Postgres.
- **Matryoshka embeddings** — one model emits multiple usable dimensions (truncate for cost).
- **Faithfulness / answer-relevance** — generation evals: is the answer supported by context / does it
  address the question.
- **Confidence gating** — refuse to answer when retrieval is too weak.
- **Citation faithfulness** — only cite a source that actually supports the claim.
- **LLM-as-judge** — use an LLM to score outputs against a rubric (with a deterministic fallback for CI).
- **Provider abstraction** — interface over model vendors so swapping (Claude↔Gemini) is a config flip.

---

*Built behind a `MOCK_LLM` switch; 68 tests + ruff green on `main`. Generation currently on Gemini 2.5
Flash (interim, while Claude-on-Vertex quota warms up); swapping to Claude is one config flip.*
