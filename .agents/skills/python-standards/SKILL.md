---
name: python-standards
description: Python 3.11+ typing, packaging, error handling, and Ruff conventions for duckdb-knowledge-base.
---

# Python Standards

Follow these rules whenever writing or modifying Python code in `src/duckdb_knowledge_base/` or `tests/`.

## 1. Environment & Tooling (`uv` + `ruff`)
- Always execute commands via `uv run` (e.g., `uv run pytest`, `uv run ruff check .`). Never invoke system `python` or `pip`.
- Manage dependencies strictly through `pyproject.toml` and `uv.lock`:
  - Core runtime deps go in `[project.dependencies]`.
  - Linux/Docker-only heavy ML deps (`docling`, `torch`, `torchvision`) remain isolated under `[project.optional-dependencies] docling` with `sys_platform == 'linux'` and explicit `pytorch-cpu` index mappings.
  - Dev-only tools (`pytest`, `ruff`) go in `[dependency-groups] dev`.
- Keep all code compliant with `ruff` (`line-length = 100`). Run `uv run ruff check .` and `uv run ruff format --check .` before finishing any task.

## 2. Python 3.11+ Typing & Data Modeling
- Use built-in generic collections (`list[str]`, `dict[str, Any]`, `tuple[int, ...]`) and PEP 604 unions (`str | None`) instead of `typing.List`, `typing.Dict`, or `typing.Optional`.
- Add explicit parameter and return type annotations to all public functions and methods in `src/duckdb_knowledge_base/`.
- Prefer `@dataclass(frozen=True, slots=True)` for immutable domain value objects (chunks, retrieval hits, config snapshots, evaluation cases) to minimize memory overhead and prevent accidental mutation.
- Use `pathlib.Path` rather than `os.path` string manipulation for all filesystem operations.

## 3. Platform-Specific & Optional Imports
- Because `ocrmac` only installs on macOS and `docling` only installs on Linux, never import platform-specific packages unconditionally at module top-level.
- Guard platform backends with `sys.platform` checks or lazy imports inside adapter functions, raising a clear domain error if an unavailable backend is invoked.

## 4. Configuration & Environment Variables
- Do not scatter `os.getenv()` or `load_dotenv()` calls across business logic modules.
- Read, parse, and validate environment variables in a single centralized config module with explicit types and bounds checking (e.g., validating `RAG_MAX_HOPS` is `1` or `2`).

## 5. Error Handling, Logging & Resource Safety
- Define and raise explicit domain exceptions rather than catching or raising bare `Exception`. Use exception chaining (`raise DomainError(...) from exc`) to preserve tracebacks.
- Use standard library `logging` (`logger = logging.getLogger(__name__)`) in `src/duckdb_knowledge_base/`; reserve `print()` strictly for CLI user output in `cli.py`.
- Use context managers (`with ...:`) for all file handles, temporary files, and network/database resources.
- Stream large document batches with generators (`Iterator[...]`) instead of materializing unbounded lists in memory.
