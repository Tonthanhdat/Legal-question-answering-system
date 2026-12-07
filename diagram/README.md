# Bộ sơ đồ hệ thống Legal System QA

Bộ sơ đồ này được dựng từ source hiện tại trên branch `main` của repository. Định dạng Mermaid (`.mmd`) có thể xem trực tiếp trên GitHub/GitLab, VS Code hoặc Mermaid Live Editor.

## Danh mục

### Sơ đồ cấu trúc

- [01 - Class Diagram](01-class-diagram.mmd)
- [02 - Component Diagram](02-component-diagram.mmd)
- [03 - Deployment Diagram](03-deployment-diagram.mmd)
- [04 - ER Diagram](04-er-diagram.mmd)
- [05 - Object Diagram](05-object-diagram.mmd)
- [06 - Package Diagram](06-package-diagram.mmd)

### Sơ đồ hành vi

- [07 - Use Case Diagram](07-use-case-diagram.mmd)
- [08 - Sequence Diagram](08-sequence-diagram.mmd)
- [09 - Activity Diagram](09-activity-diagram.mmd)
- [10 - State Machine Diagram](10-state-machine-diagram.mmd)
- [11 - DFD](11-data-flow-diagram.mmd)
- [12 - Communication Diagram](12-communication-diagram.mmd)

### Kiến trúc cấp cao

- [13 - System Context Diagram](13-system-context-diagram.mmd)
- [14 - Flowchart](14-flowchart.mmd)

## Quy ước và phạm vi

- Luồng product chính dùng `frontend_web` -> Nginx -> `backend_api`.
- Ingestion bất đồng bộ dùng Celery qua Redis; worker chạy `data_pipeline`.
- MongoDB là kho document/task/chat/auth; Neo4j là graph pháp lý; MinIO là object storage; Qdrant là vector store tùy cấu hình.
- RAG product hiện tại trong `backend_api/routers/query.py` dùng TVPL/BM25 + graph expansion; artifact path dùng `ai_rag_engine` và có thể bật dense retrieval/rerank/LLM synthesis.
- `frontend_ui` là frontend Streamlit legacy/fallback, không nằm trên product path mặc định.
- Các sơ đồ mô tả cấu trúc logic từ source, không khẳng định mọi dependency đã healthy khi container khởi động.
