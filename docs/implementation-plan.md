# Implementation Plan

## MVP milestones
- Runnable Compose stack, curated seed, grounded mock advisor, recommendations/comparison, lead capture.
- Sales dashboard, public-site ingestion, deterministic eval baseline, demo documentation.

## Production hardening checklist
- Alembic migrations, pgvector indexed retrieval, hybrid search, authentication/RBAC, secrets management.
- PII consent/retention, prompt-injection defenses, source allow-list, rate limits, audit trail.
- Structured logging, tracing, metrics, backups, ingestion monitoring, accessibility and browser tests.

## CRM integration ideas
Create or enrich Salesforce/HubSpot leads, attach transcript and citations, route by family/region,
sync disposition back for evaluation, and notify application engineering on high-value requests.

## Analytics ideas
Track starter-to-inquiry conversion, unanswered topics, recommendation engagement, product-family demand,
lead acceptance, source usefulness, and time to sales response.

## Evaluation roadmap
Grow the current deterministic checks into a reviewed golden set, retrieval recall tests, groundedness and
unsupported-claim checks, then add LLM judges calibrated against human labels.

## Deployment options
Deploy containers to ECS, Cloud Run, Kubernetes, or an internal platform with managed PostgreSQL/pgvector,
Redis, private networking, WAF, and centralized observability.
