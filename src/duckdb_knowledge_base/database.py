from collections.abc import Iterator
from contextlib import contextmanager

import duckdb

from duckdb_knowledge_base.config import Settings


@contextmanager
def open_database(settings: Settings) -> Iterator[duckdb.DuckDBPyConnection]:
    """Own the single DuckDB connection used by an application entry point."""
    database_path = settings.database_path
    database_path.parent.mkdir(parents=True, exist_ok=True)
    if database_path.exists() and database_path.is_dir():
        raise ValueError(
            f"Database path is a directory, not a DuckDB file: {database_path}. "
            "Remove the directory and create an empty file or named volume."
        )

    connection = duckdb.connect(str(database_path))
    try:
        connection.execute("SET memory_limit = ?", [settings.memory_limit])
        connection.execute("INSTALL vss;")
        connection.execute("LOAD vss;")
        connection.execute("SET hnsw_enable_experimental_persistence = true;")
        yield connection
    finally:
        connection.close()
