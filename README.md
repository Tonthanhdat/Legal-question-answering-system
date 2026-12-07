# Legal System QA — Vietnamese Legal Question Answering with Citations

Legal System QA supports legal document search, source-grounded Q&A, and the ingestion of new documents. Answers include citations that users can follow back to the source. The repository also contains research tools for comparing BM25, dense and hybrid retrieval, graph expansion, and reranking.

> This is a learning and research prototype. Results depend on the available data and configuration. Check the cited legal documents before relying on an answer in practice.

![System overview](image_of_project/fig-system-overview-v2.png)

## Contents

- [Features](#features)
- [Architecture and how it works](#architecture-and-how-it-works)
- [Repository structure](#repository-structure)
- [Quick start](#quick-start)
- [Preparing data](#preparing-data)
- [Research and evaluation](#research-and-evaluation)
- [Demo video](#demo-video)

## Features

| Area | Main capabilities |
| --- | --- |
| **Legal Q&A** | Ask questions, inspect answers and citations, open related documents, and revisit saved conversations. The interface offers data-source and retrieval settings. |
| **Legal documents** | Search and filter documents, browse the collection, read articles and clauses, inspect validity information, and download or export documents when supported. |
| **Document administration** | Preview files and metadata, upload documents, monitor tasks, review documents awaiting publication, and update validity status according to access permissions. |
| **Benchmark artifacts** | View generated experiment reports and try retrieval methods on prepared artifacts. |

### Interface

| Q&A and citations | Document search and viewer |
| --- | --- |
| ![Q&A interface](image_of_project/fig-ui-chat1.1.png) | ![Document viewer](image_of_project/fig-ui-viewer.png) |

| Document preview and ingestion | Tasks and documents |
| --- | --- |
| ![Document ingestion interface](image_of_project/fig-ui-ingest.png) | ![Task and document interface](image_of_project/fig-ui-task-doc.png) |

These screenshots are stored in the repository. The running interface depends on its data and configuration.

## Architecture and how it works

![Application architecture](architecture/main_project_architecture.svg)

`frontend_web` is an HTML, CSS, and JavaScript application served by Nginx. Requests to `/api` reach `backend_api` (FastAPI), which handles accounts, conversations, search, Q&A, and document administration. `data_pipeline` processes documents; `ai_rag_engine` provides retrieval and answer synthesis for the artifact research path.

| Component | Role |
| --- | --- |
| **MongoDB** | Stores document content and metadata, task state, conversations, and login sessions. |
| **Neo4j** | Stores legal entities and relationships for graph-based context expansion. |
| **MinIO** | Stores original files and published objects. |
| **Redis + Celery** | Queues and processes document tasks outside the HTTP request. |
| **Qdrant** | Optional vector store for embedding-based retrieval. |

### Q&A flow

![Q&A flow](image_of_project/fig-qa-pipeline-v2.png)

1. The interface sends a question and selected data source to `POST /api/v1/rag/query`.
2. The backend retrieves relevant passages or documents. For ingested data, it searches the application stores and may expand context through Neo4j relationships. In artifact mode, the engine supports BM25, dense or hybrid retrieval, graph expansion, and reranking according to configuration.
3. Evidence is ranked and linked to its source. When an LLM service is enabled, the system synthesizes an answer from that context. If synthesis is unavailable, the API can still return an evidence-based response with status information.
4. The interface displays the answer, citations, and links back to the corresponding documents when available.

**Application data** consists of documents imported or ingested into the storage services. **Benchmark artifacts** are chunk, node, edge, and report files prepared for experiments. Starting the containers does not create these datasets automatically.

### Document ingestion flow

![Document ingestion flow](image_of_project/fig-ingest-flow-v2.png)

1. An authorized user selects a file and runs **preview** to inspect its text, metadata, and article or clause structure. Metadata can be adjusted.
2. After upload is confirmed, the backend returns a `task_id` and queues the job through Redis for a Celery worker.
3. The worker processes the file and stores content and metadata in MongoDB, the original file in MinIO, and legal relationships in Neo4j. Qdrant may also be used when vector indexing is enabled.
4. The document enters the review queue. An authorized user can publish or reject it, then update its validity and version relationships.

## Repository structure

```text
Legal_system_QA/
├── frontend_web/       # Active HTML frontend, Nginx, and API proxy
├── backend_api/        # FastAPI: authentication, chat, search/RAG, ingestion
├── data_pipeline/      # Extraction, parsing, normalization, storage, graph sync, Celery worker
├── ai_rag_engine/       # Retrieval, graph expansion, reranking, answer synthesis
├── scripts/             # Data preparation, import, benchmarks, evaluation
├── configs/             # Experiment configurations
├── shared_config/       # Shared configuration and secret loading
├── architecture/        # SVG architecture diagrams
├── image_of_project/    # Illustrations and interface screenshots
├── infra/               # Infrastructure configuration and runtime data
├── docker-compose.yml   # Local service orchestration
└── .env.keys.example    # Key configuration template
```

See also the [query flow diagram](architecture/query_rag_flow.svg) and [storage data model](architecture/storage_data_model.svg).

## Quick start

**Requirements:** Docker and Docker Compose v2. LLM synthesis and external OCR services require the corresponding provider keys.

1. Create a local configuration file and add any required keys:

   ```bash
   cp .env.keys.example .env.keys
   ```

   In PowerShell, use `Copy-Item .env.keys.example .env.keys`. The backend and worker mount `.env.keys`, which is covered by `.gitignore`. Create the file even if no external service is enabled.

2. Start the interface and core services:

   ```bash
   docker compose --profile ui up -d --build
   ```

   To use Qdrant, add `--profile vector` before `up`.

3. Open the services:

   | Service | Address |
   | --- | --- |
   | Interface | http://localhost:8501 |
   | API and Swagger UI | http://localhost:8000/docs |
   | Backend health check | http://localhost:8000/health |
   | Neo4j Browser | http://localhost:7474 |
   | MinIO Console | http://localhost:9001 |

4. Stop the services:

   ```bash
   docker compose --profile ui --profile vector down
   ```

Runtime data is stored in `infra/data/` and is not committed. A fresh clone can start the interface, but search and Q&A require data to be prepared as described below.

## Preparing data

The repository contains source code and scripts, but does not bundle the full corpus, generated artifacts, or local databases. On a new machine, restore the runtime data or rebuild and import the relevant datasets.

For example, **after** TVPL artifacts have been placed in `artifacts/benchmark_artifacts/`, import their documents and graph into the application:

```bash
docker compose exec backend python -m data_pipeline.artifact_import --dataset greennode_tvpl_retrieval_vn
docker compose exec backend python -m data_pipeline.artifact_graph_import --dataset greennode_tvpl_retrieval_vn
```

Large artifacts may need to be imported in batches; see the options in `data_pipeline/artifact_graph_import.py`. For individual files, use **Document administration** to preview, upload, monitor the task, and review or publish the document. Then check search and the viewer before trying Q&A.

## Research and evaluation

Scripts in `scripts/` and settings in `configs/` support comparisons of retrieval methods, evidence quality, and answers. One example is the [three-way TVPL evaluation configuration](configs/experiments/tvpl_three_way_llm_judge.yaml). Generated results under `artifacts/` are local data and are not included in a fresh clone.

The screenshots and diagrams above illustrate the system design and interface; they are not evaluation results. Benchmark numbers should be reported together with their corpus, configuration, and run.

## Demo video

YouTube link: _To be added after the video is published._
