---
name: docker-and-ollama-ops
description: Modify or debug Dockerfile, compose.yaml, .env.example, Ollama client routing, and container volume persistence in duckdb-knowledge-base.
---

# Docker & Local Ollama Infrastructure Standards

Follow these rules whenever editing `Dockerfile`, `compose.yaml`, `.dockerignore`, or Ollama connection logic.

## 1. Host vs. Container Ollama Routing
- **Preserve Dual Host Variables**: Never hardcode `localhost:11434`. Always resolve `OLLAMA_HOST` (`http://localhost:11434`) for direct local `uv` runs and `OLLAMA_HOST_DOCKER` (`http://docker.internal`) inside Docker Compose services.
- **Graceful Ollama Health Checks**: Before running embeddings or chat generation, verify that Ollama is reachable and that `OLLAMA_EMBED_MODEL` (`nomic-embed-text`) and `OLLAMA_CHAT_MODEL` (`qwen2.5:3b`) are pulled locally, returning an actionable `ollama pull <model>` error if missing.

## 2. Container Persistence & Caching
- **Data Volume Integrity**: Ensure both `web` and `rag` services in `compose.yaml` mount `./data` consistently so `./data/rag.duckdb` and `./data/ingestion` are shared across CLI, Web UI, and host runs.
- **Docling Model Caching**: Keep Docling model cache directories persisted or pre-warmed in Docker builds/volumes so container runs do not re-download multi-hundred-MB OCR/layout weights on every invocation.

## 3. Resource & Dependency Discipline
- **CPU-Friendly Defaults**: Do not increase `OLLAMA_NUM_CTX` (`4096`), `OLLAMA_NUM_PREDICT` (`512`), or `DUCKDB_MEMORY_LIMIT` (`4GB`) in default configs without documenting RAM/CPU trade-offs in `README.md` and `.env.example`.
- **`uv.lock` Determinism**: Use `uv sync --frozen` inside `Dockerfile` so container builds remain reproducible against `uv.lock`.
