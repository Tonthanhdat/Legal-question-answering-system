# FILE MAP — backend_api/Dockerfile
#
# Runtime image của FastAPI backend. Cài dependency backend + pipeline vì API
# import handlers/parsers/RAG; copy backend_api, ai_rag_engine, data_pipeline và
# shared_config vào `/app`; `PYTHONPATH=/app` cho phép import package từ root.
# Cài fonts-dejavu-core để export PDF tiếng Việt. Command cuối chạy
# `uvicorn backend_api.main:app` trên port 8000.

FROM python:3.10-slim

WORKDIR /app

ENV PYTHONPATH=/app
ENV PIP_NO_CACHE_DIR=1
ENV PYTHONDONTWRITEBYTECODE=1

COPY ./backend_api/requirements.txt /tmp/backend.requirements.txt
COPY ./data_pipeline/requirements.txt /tmp/pipeline.requirements.txt

RUN apt-get update \
    && apt-get install -y --no-install-recommends fonts-dejavu-core \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir -r /tmp/backend.requirements.txt -r /tmp/pipeline.requirements.txt

COPY ./backend_api /app/backend_api
COPY ./ai_rag_engine /app/ai_rag_engine
COPY ./data_pipeline /app/data_pipeline
COPY ./shared_config /app/shared_config

EXPOSE 8000

CMD ["uvicorn", "backend_api.main:app", "--host", "0.0.0.0", "--port", "8000"]
