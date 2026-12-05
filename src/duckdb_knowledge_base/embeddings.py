from typing import Literal


def format_embedding_input(text: str, model: str, task: Literal["query", "document"]) -> str:
    if model.split(":", maxsplit=1)[0] == "nomic-embed-text":
        return f"search_{task}: {text}"
    return text
