import math
from typing import Literal


def format_embedding_input(text: str, model: str, task: Literal["query", "document"]) -> str:
    if model.split(":", maxsplit=1)[0] == "nomic-embed-text":
        return f"search_{task}: {text}"
    return text


def validate_embedding_vector(
    embedding: object,
    *,
    model: str,
    dimensions: int,
) -> list[float]:
    if not isinstance(embedding, (list, tuple)):
        raise TypeError(f"Ollama model {model!r} returned a malformed embedding")
    if len(embedding) != dimensions:
        raise ValueError(
            f"Embedding model {model!r} returned a vector with "
            f"{len(embedding)} dimensions; expected {dimensions}"
        )
    try:
        vector = [float(value) for value in embedding]
    except (TypeError, ValueError) as error:
        raise ValueError(f"Ollama model {model!r} returned a malformed embedding") from error
    if any(not math.isfinite(value) for value in vector):
        raise ValueError(f"Ollama model {model!r} returned a non-finite embedding value")
    return vector
