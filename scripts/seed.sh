#!/usr/bin/env sh
set -eu
docker compose exec api python -m app.ingest.seed_minimal_catalog
