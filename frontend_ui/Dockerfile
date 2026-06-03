FROM python:3.10-slim

WORKDIR /app

ENV PIP_NO_CACHE_DIR=1
ENV PYTHONDONTWRITEBYTECODE=1

RUN pip install --no-cache-dir streamlit requests pandas plotly

COPY ./frontend_ui /app/frontend_ui
COPY ./ai_rag_engine /app/ai_rag_engine

EXPOSE 8501

CMD ["streamlit", "run", "frontend_ui/app.py", "--server.port=8501", "--server.address=0.0.0.0"]
