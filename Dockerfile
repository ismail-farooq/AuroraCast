# Aurora Forecast: one image for both services in docker-compose.yml (poller + API).
# The image contains everything the live app needs: the deployed models (checked against
# models/deploy_manifest.json at build time), the chatbot's ChromaDB index and embedding model,
# and the built globe page, which FastAPI serves at "/" (the API stays under /api).
# Secrets (NASA_API_KEY, GROQ_API_KEY) are passed at run time, never baked in.

# ---- 1. web page -------------------------------------------------------------------------
FROM node:22-slim AS web
WORKDIR /web
COPY web/package.json web/package-lock.json ./
RUN npm ci
COPY web/ ./
# same origin as the API: requests go to /api/...
ENV VITE_API_URL=/
RUN npm run build

# ---- 2. Python app -----------------------------------------------------------------------
FROM python:3.11-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 \
    HF_HOME=/app/.hf
RUN pip install --no-cache-dir uv

# Dependencies: the pinned requirements.txt, but CPU-only torch. The models run on CPU, and the
# CUDA wheels requirements.txt lists for Linux would add about 3 GB.
COPY requirements.txt pyproject.toml README.md ./
COPY src ./src
RUN grep -v -E '^(nvidia-|cuda-|triton)' requirements.txt \
      | sed -E 's/^torch==([0-9.]+)/torch==\1+cpu/' > /tmp/requirements-cpu.txt \
 && uv pip install --system --no-cache \
      --extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match \
      -r /tmp/requirements-cpu.txt -e . \
 && rm /tmp/requirements-cpu.txt

COPY api ./api
COPY rag ./rag
COPY models ./models
COPY data/raw/rag/corpus.jsonl ./data/raw/rag/corpus.jsonl

# Fail the build if any deployed model file is missing or does not match its sha256.
RUN python -c "from aurora import serve; serve.verify_manifest(__import__('json').loads(serve.MANIFEST.read_text()), serve.MANIFEST.parent); print('models verified')"

# Chatbot: download the embedding model and build the ChromaDB index once, at build time.
RUN python -m rag.index
ENV HF_HUB_OFFLINE=1

COPY --from=web /web/dist ./web/dist

EXPOSE 8000
# The poller is a separate service (one poller, any number of API workers; CLAUDE.md 2026-11-25).
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "2"]
