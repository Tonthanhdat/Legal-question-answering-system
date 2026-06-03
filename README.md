# Vietnamese Legal RAG with Knowledge Graph

This repository contains the source code for a Vietnamese legal question-answering and document-management system. The project combines Retrieval-Augmented Generation (RAG), BM25 retrieval, knowledge-graph expansion, document ingestion, legal citation rendering, and a web UI for legal QA and document administration.

The runtime is intentionally organized as a multi-service application:

- `backend_api/`: FastAPI backend exposing search, QA, document viewer, ingest, review queue, publication, auth, and task APIs.
- `frontend_web/`: HTML/CSS/JavaScript frontend served by Nginx and connected to the backend API.
- `frontend_ui/`: legacy Streamlit frontend kept as a fallback/reference implementation.
- `data_pipeline/`: ingestion, parsing, metadata extraction, artifact import, graph import, and worker code.
- `ai_rag_engine/`: artifact retrieval, answer synthesis, routing, scoring, and benchmark-facing RAG utilities.
- `scripts/`: dataset, graph, benchmark, retrieval, answer generation, and LLM-judge scripts.
- `configs/`: experiment configuration files.
- `shared_config/`: shared constants and configuration helpers.
- `infra/`: Docker-facing infrastructure configuration. Runtime database volumes are ignored by git.

Large datasets, generated artifacts, local database volumes, reports, notebooks, and private keys are not committed. See `.gitignore` for the exact policy.

## Main Capabilities

- Legal QA over the TVPL-focused corpus with grounded citations.
- BM25 retrieval with knowledge-graph expansion for graph-aware QA.
- Optional LLM answer synthesis through keys configured in `.env.keys`.
- Legal document search and viewer with citation navigation.
- Document upload, OCR/preview, metadata extraction, ingest task creation, review queue, publish/reject flow.
- MongoDB, Neo4j, MinIO, Redis, backend, worker, and frontend orchestration through Docker Compose.
- Research scripts for comparing `RAG`, `RAG-rerank`, and `KL-RAG-only`.

## Repository Hygiene

The repository is prepared for pushing source code, not local runtime state. The following are intentionally ignored:

- Local secrets: `.env.keys`, `.env`, `.env.*`.
- Runtime database/object-store volumes: `infra/data/`, `infra/shared_uploads/`.
- Downloaded corpora and dataset caches: `data_pipeline/download_data/`, `data_pipeline/DuLieu_VBPL/`, `data_pipeline/DuLieu_Test/`.
- Generated benchmark outputs: `artifacts/`, `evaluation/`.
- Reports and reasoning/support documents: `docs/`, `report_research/`, `report_product/`, `UI_pic/`.
- Local notebooks, generated PDFs, LaTeX auxiliary files, logs, caches, and OS/IDE noise.

If a fresh clone needs the full research/product data state, regenerate or restore those ignored folders separately.

## Requirements

- Docker Desktop with Docker Compose.
- Python 3.10+ if running scripts outside Docker.
- API keys in `.env.keys` if LLM synthesis or LLM judge is enabled.

Create the local key file:

```powershell
Copy-Item .env.keys.example .env.keys
```

Then fill in the required provider keys. `.env.keys` is intentionally ignored by git.

## Run With Docker

Start the backend stack:

```powershell
docker compose up -d --build mongodb neo4j minio redis backend worker
```

Start the HTML frontend as well:

```powershell
docker compose --profile ui up -d --build
```

Open:

- Frontend: `http://localhost:8501`
- Backend API docs: `http://localhost:8000/docs`
- MinIO console: `http://localhost:9001`
- Neo4j browser: `http://localhost:7474`

Stop the stack:

```powershell
docker compose --profile ui down
```

The local database state is stored under `infra/data/`, which is ignored and should not be pushed.

## Data And Graph Import

The source code is committed, but benchmark artifacts and local datasets are not. To use the TVPL product QA path on a fresh machine, restore or rebuild the benchmark artifacts under `artifacts/`, then import them into the runtime databases.

Typical TVPL import flow inside the backend container:

```powershell
docker compose exec backend python -m data_pipeline.artifact_import --dataset greennode_tvpl_retrieval_vn
docker compose exec backend python -m data_pipeline.artifact_graph_import --dataset greennode_tvpl_retrieval_vn
```

For large graph imports, use batching:

```powershell
docker compose exec backend python -m data_pipeline.artifact_graph_import --dataset greennode_tvpl_retrieval_vn --limit-nodes 1000 --offset-nodes 0 --skip-relations
docker compose exec backend python -m data_pipeline.artifact_graph_import --dataset greennode_tvpl_retrieval_vn --skip-nodes --limit-relations 500 --offset-relations 0
```

Increase offsets until all node bindings and relations are imported.

## Research Evaluation

The project includes scripts for retrieval and answer evaluation. Example three-way answer evaluation:

```powershell
python scripts/evaluate_artifact_answers.py --config configs/experiments/tvpl_three_way_llm_judge.yaml
python scripts/evaluate_artifact_llm_judge.py --config configs/experiments/tvpl_three_way_llm_judge.yaml --sample-limit 100
python scripts/select_llm_judge_examples.py --config configs/experiments/tvpl_three_way_llm_judge.yaml --top-n 8 --require-clean-legal-query
```

Generated results are written under `artifacts/` and are ignored by git.

## Development Notes

- Keep `.env.keys` local. Commit only `.env.keys.example`.
- Do not commit `infra/data/`, `artifacts/`, downloaded datasets, generated reports, or notebook scratch files.
- The current product-facing frontend is `frontend_web/`.
- The Streamlit app in `frontend_ui/` is retained for legacy comparison and fallback only.
- If the UI returns authentication errors, configure the backend auth variables or use the expected admin/user credentials for the local environment.

## Useful Paths

- `docker-compose.yml`: primary local orchestration file.
- `backend_api/routers/`: API route definitions.
- `frontend_web/app.js`: frontend state, rendering, and API integration.
- `data_pipeline/artifact_import.py`: import benchmark artifact corpus into product schema.
- `data_pipeline/artifact_graph_import.py`: import artifact graph bindings/relations into Neo4j runtime.
- `configs/experiments/tvpl_three_way_llm_judge.yaml`: three-way TVPL evaluation config.
