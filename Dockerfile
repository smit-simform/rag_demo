FROM python:3.12-slim
WORKDIR /app
ARG APP_PORT=8000
ENV APP_PORT=${APP_PORT} \
    UV_SYSTEM_PYTHON=1 \
    UV_NO_CACHE=1
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv
COPY requirements.txt .
RUN uv pip install --system --no-cache -r requirements.txt
COPY config.py chunking.py embeddings.py ingest_service.py retrieval_service.py rag_agent.py schemas.py telemetry.py api.py ./
EXPOSE ${APP_PORT}
CMD ["sh", "-c", "uvicorn api:app --host 0.0.0.0 --port ${APP_PORT:-8000}"]
