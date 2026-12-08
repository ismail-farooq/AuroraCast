# builds one image used by both the poller and the api in docker-compose.yml
# it has the models (hash checked against deploy_manifest.json), the chatbot index and
# embedding model, and the built globe page which fastapi serves at / (api is under /api)
# api keys get passed in when it runs, theyre not baked into the image

# step 1: build the web page
FROM node:22-slim AS web
WORKDIR /web
COPY web/package.json web/package-lock.json ./
RUN npm ci
COPY web/ ./
# same origin as the api so requests just go to /api/...
ENV VITE_API_URL=/
RUN npm run build

# step 2: python app
FROM python:3.11-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 \
    HF_HOME=/app/.hf
RUN pip install --no-cache-dir uv

# install requirements.txt but with cpu only torch, everything runs on cpu anyway
# and the cuda wheels would add like 3 GB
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

# stop the build if a model file is missing or its sha256 is wrong
RUN python -c "from aurora import serve; serve.verify_manifest(__import__('json').loads(serve.MANIFEST.read_text()), serve.MANIFEST.parent); print('models verified')"

# download the embedding model and build the chatbot index once here
RUN python -m rag.index
ENV HF_HUB_OFFLINE=1

COPY --from=web /web/dist ./web/dist

EXPOSE 8000
# poller runs as its own service, so one poller and as many api workers as you want
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "2"]
