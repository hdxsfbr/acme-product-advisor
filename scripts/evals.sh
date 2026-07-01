#!/usr/bin/env sh
set -eu
docker compose exec api python -m app.evals.run
