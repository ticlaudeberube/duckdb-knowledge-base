FROM python:3.11-slim

COPY --from=ghcr.io/astral-sh/uv:0.8.18 /uv /uvx /bin/

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PATH="/app/.venv/bin:$PATH"

WORKDIR /app

COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --extra docling --extra rerank --no-install-project

COPY README.md ./
COPY src ./src
RUN uv sync --frozen --no-dev --extra docling --extra rerank

ENTRYPOINT ["duckdb-knowledge-base"]
