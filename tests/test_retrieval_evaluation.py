from pathlib import Path
from time import perf_counter

from duckdb_knowledge_base.store import ChunkStore


def recall_at_k(ranked_sources: list[list[str]], relevant_sources: list[set[str]], k: int) -> float:
    recalls = []
    for ranked, relevant in zip(ranked_sources, relevant_sources, strict=True):
        found = len(set(ranked[:k]) & relevant)
        recalls.append(found / len(relevant) if relevant else 1.0)
    return sum(recalls) / len(recalls)


def mean_reciprocal_rank(
    ranked_sources: list[list[str]], relevant_sources: list[set[str]]
) -> float:
    reciprocal_ranks = []
    for ranked, relevant in zip(ranked_sources, relevant_sources, strict=True):
        rank = next(
            (index for index, source in enumerate(ranked, start=1) if source in relevant),
            None,
        )
        reciprocal_ranks.append(1 / rank if rank is not None else 0.0)
    return sum(reciprocal_ranks) / len(reciprocal_ranks)


def test_fixed_retrieval_corpus_meets_quality_gates(tmp_path: Path) -> None:
    database_path = tmp_path / "evaluation.duckdb"
    cases = [
        (
            "quokka",
            [1.0, 0.0, 0.0],
            {"keyword.pdf", "mixed.pdf"},
        ),
        (
            "boreal fox",
            [0.0, 1.0, 0.0],
            {"semantic.pdf", "mixed.pdf"},
        ),
        (
            "quokka habitat",
            [0.707, 0.707, 0.0],
            {"mixed.pdf"},
        ),
    ]

    with ChunkStore(database_path, embedding_dimensions=3, memory_limit="1GB") as store:
        with store.replace_source("keyword.pdf"):
            store.insert_chunks([("keyword.pdf", "The quokka is a marsupial", [1.0, 0.0, 0.0])])
        with store.replace_source("semantic.pdf"):
            store.insert_chunks(
                [("semantic.pdf", "A boreal fox lives in cold habitat", [0.0, 1.0, 0.0])]
            )
        with store.replace_source("mixed.pdf"):
            store.insert_chunks(
                [("mixed.pdf", "A quokka habitat in a coastal reserve", [0.707, 0.707, 0.0])]
            )
        with store.replace_source("unrelated.pdf"):
            store.insert_chunks(
                [("unrelated.pdf", "A quantum telescope measures stars", [0.0, 0.0, 1.0])]
            )
        store.refresh_fts_index()

        ranked_sources = []
        elapsed = []
        for query, embedding, _expected in cases:
            started = perf_counter()
            results = store.search(query, embedding, top_k=6)
            elapsed.append(perf_counter() - started)
            ranked_sources.append([source for source, _content, _score in results])

    relevant_sources = [expected for _query, _embedding, expected in cases]

    assert recall_at_k(ranked_sources, relevant_sources, k=6) >= 0.90
    assert mean_reciprocal_rank(ranked_sources, relevant_sources) >= 0.80
    assert max(elapsed) < 1.0


def test_unrelated_query_corpus_is_answered_as_insufficient(monkeypatch, tmp_path: Path) -> None:
    from types import SimpleNamespace

    from duckdb_knowledge_base.rag import ask

    class FakeClient:
        def embed(self, **_kwargs):
            return SimpleNamespace(embeddings=[[0.0, 0.0, 1.0]])

        def chat(self, *, messages, **_kwargs):
            prompt = messages[0]["content"]
            assert "If the context does not contain" in prompt
            return SimpleNamespace(
                message=SimpleNamespace(content="The context does not contain the answer")
            )

    database_path = tmp_path / "evaluation.duckdb"
    with ChunkStore(database_path, embedding_dimensions=3, memory_limit="1GB") as store:
        with store.replace_source("unrelated.pdf"):
            store.insert_chunks(
                [("unrelated.pdf", "A quantum telescope measures stars", [0.0, 0.0, 1.0])]
            )
        store.refresh_fts_index()

        monkeypatch.setattr(
            "duckdb_knowledge_base.providers.ollama.Client",
            lambda **_kwargs: FakeClient(),
        )
        settings = SimpleNamespace(
            ollama_host="http://localhost:11434",
            embedding_model="test",
            embedding_dimensions=3,
            chat_model="test-chat",
            context_length=4096,
            max_output_tokens=512,
            prompt_min_chars=512,
            prompt_chars_per_token=4,
            top_k=6,
        )

        answer = ask("What is the recipe for pasta?", settings, store)

    assert "does not contain" in answer.text
