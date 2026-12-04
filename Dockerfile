FROM python:3.12-slim
WORKDIR /app
ARG APP_PORT=8000
ENV APP_PORT=${APP_PORT} \
    UV_SYSTEM_PYTHON=1 \
    UV_NO_CACHE=1
# Corporate TLS inspection (Zscaler) re-signs HTTPS traffic; trust its root CA so
# outbound calls (OpenRouter, HF) verify. Drop extra *.crt files into certs/.
COPY certs/ /usr/local/share/ca-certificates/
RUN update-ca-certificates
ENV SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt \
    REQUESTS_CA_BUNDLE=/etc/ssl/certs/ca-certificates.crt

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv
COPY requirements.txt .
RUN uv pip install --system --no-cache -r requirements.txt
# eMudhra emSign CA incident: pip < 26.2.2 trusts its vendored certifi bundle,
# and certifi < 2026.10.19 still includes the compromised root.
RUN uv pip install --system --no-cache "pip>=26.2.2" "certifi>=2026.10.19"

# Guardrails Tier 2: pre-download Prompt Guard 2 ONNX weights as its own layer
# so app rebuilds don't re-fetch (~72MB). Override at build time:
#   docker build --build-arg GUARD_ONNX_MODEL_ID=<other-repo> .
# If GUARD_ONNX_FILE differs from this default, the app fetches it on first run.
ARG GUARD_ONNX_MODEL_ID=gravitee-io/Llama-Prompt-Guard-2-22M-onnx
ARG GUARD_ONNX_FILE=model.quant.onnx
RUN python -c "from huggingface_hub import snapshot_download; \
snapshot_download('${GUARD_ONNX_MODEL_ID}', allow_patterns=['${GUARD_ONNX_FILE}', 'config.json', 'tokenizer.json', 'tokenizer_config.json', 'special_tokens_map.json'])"

COPY app/ ./app/
EXPOSE ${APP_PORT}
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${APP_PORT:-8000}"]
