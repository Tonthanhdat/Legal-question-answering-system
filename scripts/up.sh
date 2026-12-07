#!/usr/bin/env bash

# FILE MAP — scripts/up.sh
#
# Entry point chạy local stack hiện tại. Kiểm tra Docker/Docker Compose v2, cảnh
# báo nếu thiếu `.env.keys`, sau đó chạy profile `ui` và `vector` với rebuild.
# Services: MongoDB, Neo4j, MinIO, Redis, Qdrant, backend, worker, frontend.
# URL sau khi chạy: frontend 8501, API docs 8000/docs, MinIO 9001, Neo4j 7474.
# Thiếu Docker/Compose hoặc compose failure -> exit non-zero; thiếu key chỉ warning.

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"

cd "${PROJECT_ROOT}"

if ! command -v docker >/dev/null 2>&1; then
  echo "Docker is not installed or is not available in PATH." >&2
  exit 1
fi

if ! docker compose version >/dev/null 2>&1; then
  echo "Docker Compose v2 is required (docker compose)." >&2
  exit 1
fi

if [[ ! -f .env.keys ]]; then
  echo "Warning: .env.keys was not found. Optional LLM/OCR features may be disabled."
  echo "Create it from .env.keys.example if those features are needed."
fi

echo "Starting the legal QA stack and rebuilding images when needed..."
docker compose \
  --profile ui \
  --profile vector \
  up -d --build \
  mongodb neo4j minio redis qdrant backend worker frontend

echo
echo "Project is starting."
echo "Frontend:    http://localhost:8501"
echo "Backend API: http://localhost:8000/docs"
echo "MinIO:       http://localhost:9001"
echo "Neo4j:       http://localhost:7474"
