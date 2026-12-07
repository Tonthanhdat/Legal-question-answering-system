# FILE MAP — data_pipeline/Dockerfile
#
# Runtime image của Celery worker. Cài dependency data pipeline, copy pipeline +
# ai_rag_engine + shared_config, rồi chạy `data_pipeline.workers.celery_app`
# với concurrency=2. Worker không expose HTTP; nó nhận task từ Redis và ghi kết
# quả vào MongoDB/Neo4j/MinIO/Qdrant theo pipeline.

FROM python:3.10-slim

WORKDIR /app

ENV PYTHONPATH=/app
ENV PIP_NO_CACHE_DIR=1
ENV PYTHONDONTWRITEBYTECODE=1

COPY ./data_pipeline/requirements.txt /tmp/data_pipeline.requirements.txt

RUN pip install --no-cache-dir -r /tmp/data_pipeline.requirements.txt

COPY ./data_pipeline /app/data_pipeline
COPY ./ai_rag_engine /app/ai_rag_engine
COPY ./shared_config /app/shared_config

CMD ["celery", "-A", "data_pipeline.workers.celery_app", "worker", "--loglevel=info", "--concurrency=2"]
