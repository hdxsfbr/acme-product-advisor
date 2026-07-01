#!/usr/bin/env sh
set -eu
cp -n .env.example .env || true
docker compose up --build -d
docker compose exec api python -m app.ingest.seed_minimal_catalog
