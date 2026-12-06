from pathlib import Path
from time import sleep

import duckdb
import pytest

from duckdb_knowledge_base.telemetry import (
    RunTelemetry,
    config_snapshot,
    percentile,
)


def test_measure_accumulates_repeated_stage_durations() -> None:
    telemetry = RunTelemetry()

    with telemetry.measure("embed_ms"):
        sleep(0.01)
    with telemetry.measure("embed_ms"):
        sleep(0.01)
    with telemetry.measure("parse_ms"):
        sleep(0.001)

    assert set(telemetry.stage_ms) == {"embed_ms", "parse_ms"}
    assert telemetry.stage_ms["embed_ms"] >= telemetry.stage_ms["parse_ms"]
    assert telemetry.stage_ms["embed_ms"] >= 20.0


def test_measure_records_duration_when_the_block_raises() -> None:
    telemetry = RunTelemetry()

    try:
        with telemetry.measure("duckdb_write_ms"):
            raise RuntimeError("write failed")
    except RuntimeError:
        pass

    assert "duckdb_write_ms" in telemetry.stage_ms


def test_record_counter_stores_latest_value() -> None:
    telemetry = RunTelemetry()

    telemetry.record_counter("candidate_count", 3)
    telemetry.record_counter("candidate_count", 5)

    assert telemetry.counters["candidate_count"] == 5


def test_capture_duckdb_stats_reports_allocator_breakdown_and_file_size(tmp_path: Path) -> None:
    database_path = tmp_path / "telemetry.duckdb"
    connection = duckdb.connect(str(database_path))
    telemetry = RunTelemetry()

    telemetry.capture_duckdb_stats(connection, str(database_path))

    assert telemetry.duckdb_memory_mb
    assert telemetry.total_memory_mb() >= 0.0
    assert telemetry.db_file_mb > 0.0

    connection.close()


def test_capture_duckdb_stats_does_not_double_count_the_total() -> None:
    connection = duckdb.connect(":memory:")
    telemetry = RunTelemetry()

    telemetry.capture_duckdb_stats(connection, ":memory:")
    first_total = telemetry.total_memory_mb()
    telemetry.capture_duckdb_stats(connection, ":memory:")

    assert telemetry.total_memory_mb() == first_total

    connection.close()


def test_to_dict_exposes_a_total_memory_key() -> None:
    connection = duckdb.connect(":memory:")
    telemetry = RunTelemetry()
    telemetry.capture_duckdb_stats(connection, ":memory:")

    payload = telemetry.to_dict()

    assert set(payload) == {"stage_ms", "counters", "duckdb_memory_mb", "db_file_mb"}
    assert payload["duckdb_memory_mb"]["TOTAL_MB"] == pytest.approx(
        sum(value for key, value in payload["duckdb_memory_mb"].items() if key != "TOTAL_MB")
    )

    connection.close()


def test_merge_combines_stage_timings_and_keeps_the_peak_memory() -> None:
    base = RunTelemetry()
    with base.measure("embed_ms"):
        pass
    base.record_counter("chunk_count", 4)

    other = RunTelemetry()
    with other.measure("embed_ms"):
        pass
    with other.measure("parse_ms"):
        pass
    other.record_counter("chunk_count", 9)

    base.merge(other)

    assert set(base.stage_ms) == {"embed_ms", "parse_ms"}
    assert base.counters["chunk_count"] == 9


def test_percentile_returns_zero_for_empty_input() -> None:
    assert percentile([], 50) == 0.0


def test_percentile_orders_values() -> None:
    values = [10.0, 20.0, 30.0, 40.0, 100.0]

    assert percentile(values, 50) == 30.0
    assert percentile(values, 95) == 88.0
    assert percentile(values, 0) == 10.0
    assert percentile(values, 100) == 100.0


def test_percentile_interpolates_between_central_values() -> None:
    assert percentile([10.0, 20.0], 50) == 15.0
    assert percentile([5.0], 50) == 5.0


def test_from_blocks_rebuilds_a_collector_from_serialized_telemetry() -> None:
    blocks = [
        {
            "stage_ms": {"query_embed_ms": 10.0, "llm_generate_ms": 20.0},
            "counters": {"candidate_count": 6},
            "duckdb_memory_mb": {"TOTAL_MB": 64.0},
            "db_file_mb": 3.0,
        },
        {
            "stage_ms": {"query_embed_ms": 5.0},
            "counters": {"candidate_count": 3},
            "duckdb_memory_mb": {"TOTAL_MB": 32.0},
            "db_file_mb": 5.0,
        },
        None,
    ]

    collector = RunTelemetry.from_blocks(blocks)

    assert collector.stage_ms["query_embed_ms"] == 15.0
    assert collector.stage_ms["llm_generate_ms"] == 20.0
    assert collector.counters["candidate_count"] == 3
    assert collector.duckdb_memory_mb["TOTAL_MB"] == 64.0
    assert collector.db_file_mb == 5.0


def test_config_snapshot_reports_models_flags_and_reserved_flags() -> None:
    class FakeSettings:
        chat_model = "qwen2.5:3b"
        embedding_model = "nomic-embed-text"
        embedding_dimensions = 768
        top_k = 6
        chunk_size = 1000
        chunk_overlap = 150
        retrieval_candidate_multiplier = 4
        context_length = 4096
        max_output_tokens = 512
        memory_limit = "4GB"
        multi_hop_enabled = True
        rewrite_enabled = False
        max_hops = 2

    snapshot = config_snapshot(FakeSettings())

    assert snapshot["chat_model"] == "qwen2.5:3b"
    assert snapshot["embedding_dimensions"] == 768
    assert snapshot["feature_flags"]["RAG_MULTI_HOP_ENABLED"] is True
    assert snapshot["feature_flags"]["RAG_REWRITE_ENABLED"] is False
    assert snapshot["feature_flags"]["RAG_MAX_HOPS"] == 2
    assert snapshot["reserved_feature_flags"] == {
        "RAG_GRAPH_ENABLED": False,
        "RAG_RERANK_ENABLED": False,
        "RAG_CACHE_ENABLED": False,
    }


def test_config_snapshot_tolerates_a_partial_settings_object() -> None:
    class FakeSettings:
        chat_model = "qwen2.5:3b"

    snapshot = config_snapshot(FakeSettings())

    assert snapshot["chat_model"] == "qwen2.5:3b"
    assert snapshot["embedding_model"] is None
    assert snapshot["feature_flags"]["RAG_MULTI_HOP_ENABLED"] is False
