"""Stage-level telemetry for ingestion and retrieval runs.

The collector is deliberately small and dependency-free: it measures stage
durations with :func:`time.perf_counter`, records scalar counters, and can
capture DuckDB allocator memory plus the on-disk database footprint. It is the
measurement substrate used by the A/B benchmarking workflow to compare two
evaluation reports with the ``benchmark-diff`` command.
"""

from __future__ import annotations

import contextlib
import os
import threading
import time
from collections.abc import Generator, Iterable
from dataclasses import dataclass, field
from typing import Any

import duckdb

BYTES_PER_MB = 1024.0 * 1024.0

#: Ingestion stage names.
INGESTION_STAGES = (
    "parse_ms",
    "extract_ms",
    "quality_gate_ms",
    "profile_ms",
    "chunk_ms",
    "embed_ms",
    "duckdb_write_ms",
)

#: Retrieval stage names.
RETRIEVAL_STAGES = (
    "cache_lookup_ms",
    "query_embed_ms",
    "vector_fts_ms",
    "rerank_ms",
    "graph_traverse_ms",
    "rewrite_ms",
    "evidence_gap_ms",
    "llm_generate_ms",
)

#: Counter names recorded by the pipeline.
RETRIEVAL_COUNTERS = (
    "cache_hit",
    "candidate_count",
    "final_context_chars",
    "graph_nodes_traversed",
)


def percentile(values: list[float], pct: float) -> float:
    """Return the ``pct`` percentile of ``values`` by linear interpolation.

    Linear interpolation is used instead of nearest-rank indexing so that the
    reported median of an even-sized sample is the midpoint of the two central
    values rather than the lower one. Rounding to two decimals keeps the
    artifacts readable.
    """
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return round(ordered[0], 2)
    position = (pct / 100.0) * (len(ordered) - 1)
    lower_index = min(len(ordered) - 1, int(position))
    upper_index = min(len(ordered) - 1, lower_index + 1)
    weight = position - lower_index
    return round(ordered[lower_index] + (ordered[upper_index] - ordered[lower_index]) * weight, 2)


@dataclass
class RunTelemetry:
    """Accumulate stage timings, counters, and memory footprint for one run."""

    stage_ms: dict[str, float] = field(default_factory=dict)
    counters: dict[str, int | float | bool] = field(default_factory=dict)
    duckdb_memory_mb: dict[str, float] = field(default_factory=dict)
    db_file_mb: float = 0.0
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)

    @contextlib.contextmanager
    def measure(self, stage: str) -> Generator[None, None, None]:
        """Time the enclosed block and add its duration to ``stage``.

        An unknown stage name is a programming error: the vocabulary in
        :data:`INGESTION_STAGES` and :data:`RETRIEVAL_STAGES` is what makes
        two runs comparable, so a typo must not silently create a new metric.
        """
        if stage not in INGESTION_STAGES and stage not in RETRIEVAL_STAGES:
            raise ValueError(
                f"Unknown telemetry stage {stage!r}. Add it to INGESTION_STAGES or "
                "RETRIEVAL_STAGES in telemetry.py."
            )
        start = time.perf_counter()
        try:
            yield
        finally:
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            with self._lock:
                previous = self.stage_ms.get(stage, 0.0)
                self.stage_ms[stage] = round(previous + elapsed_ms, 2)

    def record_counter(self, key: str, value: float | bool) -> None:
        with self._lock:
            self.counters[key] = value

    def merge(self, other: RunTelemetry) -> None:
        """Accumulate the stage timings and counters of ``other`` into this collector."""
        with self._lock:
            for stage, value in other.stage_ms.items():
                previous = self.stage_ms.get(stage, 0.0)
                self.stage_ms[stage] = round(previous + float(value), 2)
            self.counters.update(other.counters)
            for tag, value in other.duckdb_memory_mb.items():
                self.duckdb_memory_mb[tag] = max(self.duckdb_memory_mb.get(tag, 0.0), float(value))
            self.db_file_mb = max(self.db_file_mb, other.db_file_mb)

    @classmethod
    def from_blocks(cls, blocks: Iterable[dict[str, Any] | None]) -> RunTelemetry:
        """Rebuild a collector from serialized telemetry blocks.

        This is the inverse of :meth:`to_dict` and lets a caller aggregate the
        telemetry of many recorded cases into one run-level collector.
        """
        collector = cls()
        for block in blocks:
            if not isinstance(block, dict):
                continue
            stage_ms = block.get("stage_ms")
            if isinstance(stage_ms, dict):
                for stage, value in stage_ms.items():
                    key = str(stage)
                    collector.stage_ms[key] = round(
                        collector.stage_ms.get(key, 0.0) + float(value), 2
                    )
            counters = block.get("counters")
            if isinstance(counters, dict):
                collector.counters.update(counters)
            memory = block.get("duckdb_memory_mb")
            if isinstance(memory, dict):
                for tag, value in memory.items():
                    key = str(tag)
                    collector.duckdb_memory_mb[key] = max(
                        collector.duckdb_memory_mb.get(key, 0.0), float(value)
                    )
            collector.db_file_mb = max(
                collector.db_file_mb, float(block.get("db_file_mb", 0.0) or 0.0)
            )
        return collector

    def capture_duckdb_stats(self, conn: duckdb.DuckDBPyConnection, db_path: str) -> None:
        """Record the DuckDB allocator breakdown and the database file size.

        The ``duckdb_memory()`` tags partition the allocator, so their sum is the
        total footprint. ``TOTAL_MB`` is derived during serialization instead of
        being stored in :attr:`duckdb_memory_mb`, so repeated captures cannot sum
        the total twice and drift.
        """
        rows = conn.execute(
            "SELECT tag, ROUND(memory_usage_bytes / (1024.0 * 1024.0), 2) AS mb "
            "FROM duckdb_memory()"
        ).fetchall()
        with self._lock:
            self.duckdb_memory_mb = {str(tag): float(mb) for tag, mb in rows}
        if os.path.exists(db_path):
            self.db_file_mb = round(os.path.getsize(db_path) / BYTES_PER_MB, 2)

    def total_memory_mb(self) -> float:
        """Return the summed DuckDB allocator footprint in megabytes."""
        with self._lock:
            return round(sum(self.duckdb_memory_mb.values()), 2)

    def to_dict(self) -> dict[str, Any]:
        with self._lock:
            stage_ms = dict(self.stage_ms)
            counters = dict(self.counters)
            memory = dict(self.duckdb_memory_mb)
            db_file_mb = self.db_file_mb
        memory["TOTAL_MB"] = round(sum(memory.values()), 2)
        return {
            "stage_ms": stage_ms,
            "counters": counters,
            "duckdb_memory_mb": memory,
            "db_file_mb": db_file_mb,
        }


def config_snapshot(settings: Any) -> dict[str, Any]:
    """Describe the active configuration so a run artifact is self-describing.

    Only flags that exist today are reported. Reserved future flags are kept
    separate so evaluation artifacts can distinguish enabled behavior.
    """
    return {
        "chat_model": getattr(settings, "chat_model", None),
        "embedding_model": getattr(settings, "embedding_model", None),
        "embedding_dimensions": getattr(settings, "embedding_dimensions", None),
        "top_k": getattr(settings, "top_k", None),
        "chunk_size": getattr(settings, "chunk_size", None),
        "chunk_overlap": getattr(settings, "chunk_overlap", None),
        "retrieval_candidate_multiplier": getattr(settings, "retrieval_candidate_multiplier", None),
        "rrf_min_score": getattr(settings, "rrf_min_score", 0.0),
        "context_length": getattr(settings, "context_length", None),
        "max_output_tokens": getattr(settings, "max_output_tokens", None),
        "memory_limit": getattr(settings, "memory_limit", None),
        "feature_flags": {
            "RAG_MULTI_HOP_ENABLED": bool(getattr(settings, "multi_hop_enabled", False)),
            "RAG_REWRITE_ENABLED": bool(getattr(settings, "rewrite_enabled", False)),
            "RAG_MAX_HOPS": int(getattr(settings, "max_hops", 1)),
            "RAG_MARKDOWN_BUFFER_ENABLED": bool(
                getattr(settings, "markdown_buffer_enabled", False)
            ),
            "RAG_EXTRACT_BACKEND": getattr(settings, "extract_backend", "auto"),
            "RAG_AGENT_MODE": getattr(settings, "agent_mode", "heuristic"),
            "RAG_OCR_LANGUAGES": ",".join(getattr(settings, "ocr_languages", ("fr", "en"))),
            "RAG_TABLE_MODE": getattr(settings, "table_mode", "accurate"),
            "OLLAMA_VISION_MODEL": getattr(settings, "vision_model", "qwen3-vl:2b"),
            "RAG_METADATA_FILTER_ENABLED": bool(
                getattr(settings, "metadata_filter_enabled", False)
            ),
            "RAG_DEFAULT_MIN_QUERY_QUALITY": getattr(
                settings,
                "default_min_query_quality",
                0.0,
            ),
            "RAG_RERANK_ENABLED": bool(getattr(settings, "rerank_enabled", False)),
            "RAG_RERANK_MODEL": getattr(settings, "rerank_model", None),
            "RAG_RERANK_TOP_N": getattr(settings, "rerank_top_n", 0),
            "RAG_CACHE_ENABLED": bool(getattr(settings, "cache_enabled", False)),
            "RAG_CACHE_SIMILARITY_THRESHOLD": getattr(
                settings,
                "cache_similarity_threshold",
                0.0,
            ),
        },
        "reserved_feature_flags": {
            "RAG_GRAPH_ENABLED": False,
            "RAG_RERANK_ENABLED": False,
            "RAG_CACHE_ENABLED": False,
        },
    }
