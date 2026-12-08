import json
import logging
from collections.abc import Sequence
from dataclasses import dataclass

import ollama

from duckdb_knowledge_base.embeddings import format_embedding_input, validate_embedding_vector
from duckdb_knowledge_base.protocols import ChatHistoryMessage

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class EvidenceGap:
    needs_second_hop: bool
    follow_up_query: str | None


class OllamaEvidenceGapDetector:
    def __init__(self, host: str, model: str, max_output_tokens: int) -> None:
        self._client = ollama.Client(host=host)
        self._model = model
        self._max_output_tokens = max_output_tokens

    def detect(
        self,
        question: str,
        history: Sequence[ChatHistoryMessage] | None,
        evidence: str,
    ) -> EvidenceGap | None:
        history_text = ""
        if history:
            history_text = "\nRecent conversation:\n" + "\n".join(
                f"{message.role}: {message.content}" for message in history
            )
        try:
            response = self._client.chat(
                model=self._model,
                messages=[
                    {
                        "role": "user",
                        "content": (
                            "Review whether the evidence can answer the question. "
                            "Return exactly one JSON object with "
                            '{"needs_second_hop": boolean, '
                            '"follow_up_query": string, "reason": string}. '
                            "Set needs_second_hop false and follow_up_query to an empty "
                            "string if no follow-up retrieval is needed.\n"
                            f"{history_text}\nQuestion: {question}\nEvidence:\n{evidence}"
                        ),
                    }
                ],
                options={"num_predict": min(self._max_output_tokens, 128)},
            )
        except (ollama.RequestError, ollama.ResponseError, AttributeError):
            return None
        try:
            payload = json.loads(response.message.content.strip())
        except (json.JSONDecodeError, AttributeError):
            return None
        if not isinstance(payload, dict):
            return None
        if set(payload) != {"needs_second_hop", "follow_up_query", "reason"}:
            return None
        if not isinstance(payload["needs_second_hop"], bool):
            return None
        if not isinstance(payload["follow_up_query"], str):
            return None
        if not isinstance(payload["reason"], str):
            return None
        return EvidenceGap(
            needs_second_hop=payload["needs_second_hop"],
            follow_up_query=payload["follow_up_query"].strip() or None,
        )


class OllamaQueryRewriter:
    def __init__(self, host: str, model: str, max_chars: int, max_output_tokens: int) -> None:
        self._client = ollama.Client(host=host)
        self._model = model
        self._max_chars = max_chars
        self._max_output_tokens = max_output_tokens

    def rewrite(
        self,
        question: str,
        history: Sequence[ChatHistoryMessage],
    ) -> str | None:
        history_text = "\n".join(f"{message.role}: {message.content}" for message in history)
        try:
            response = self._client.chat(
                model=self._model,
                format="json",
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "Make the smallest change necessary to turn the latest question "
                            "into a standalone search query. Use history only to resolve "
                            "references and carry forward relevant entities. Preserve every "
                            "other part of the question. Do not broaden it or answer it. "
                            'Return exactly one JSON object with "standalone_query".'
                        ),
                    },
                    {
                        "role": "user",
                        "content": (
                            f"Conversation history:\n{history_text}\n\nLatest question:\n{question}"
                        ),
                    },
                ],
                options={"num_predict": self._max_output_tokens},
            )
        except (ollama.RequestError, ollama.ResponseError) as error:
            logger.warning(
                "Could not rewrite chat question with Ollama model %r: %s",
                self._model,
                error,
            )
            return None

        content = getattr(getattr(response, "message", None), "content", None)
        if not isinstance(content, str):
            logger.warning("Query rewriter returned no text for model %r", self._model)
            return None
        try:
            payload = json.loads(content.strip())
        except json.JSONDecodeError:
            logger.warning("Query rewriter returned malformed JSON for model %r", self._model)
            return None
        if not isinstance(payload, dict) or set(payload) != {"standalone_query"}:
            logger.warning(
                "Query rewriter returned an unexpected JSON shape for model %r",
                self._model,
            )
            return None
        candidate = payload["standalone_query"]
        if not isinstance(candidate, str):
            return None
        candidate = candidate.strip()
        if not candidate or len(candidate) > self._max_chars:
            return None
        return candidate


class OllamaQueryEmbedder:
    def __init__(
        self,
        host: str,
        model: str,
        dimensions: int,
        client: ollama.Client | None = None,
    ) -> None:
        self._client = client if client is not None else ollama.Client(host=host)
        self._model = model
        self._dimensions = dimensions

    def embed_query(self, text: str) -> list[float]:
        try:
            response = self._client.embed(
                model=self._model,
                input=format_embedding_input(text, self._model, "query"),
            )
        except (ollama.RequestError, ollama.ResponseError) as error:
            raise RuntimeError(
                f"Could not embed the query with Ollama model {self._model!r}: {error}"
            ) from error
        batch_embeddings = getattr(response, "embeddings", None)
        if not isinstance(batch_embeddings, (list, tuple)) or len(batch_embeddings) != 1:
            raise RuntimeError(f"Ollama model {self._model!r} returned no query embedding")
        return validate_embedding_vector(
            batch_embeddings[0],
            model=self._model,
            dimensions=self._dimensions,
        )


class OllamaAnswerGenerator:
    def __init__(
        self,
        host: str,
        model: str,
        prompt_min_chars: int,
        prompt_chars_per_token: int,
    ) -> None:
        self._client = ollama.Client(host=host)
        self._model = model
        self._prompt_min_chars = prompt_min_chars
        self._prompt_chars_per_token = prompt_chars_per_token

    def generate_answer(
        self,
        question: str,
        context: str,
        context_length: int,
        max_output_tokens: int,
        history: Sequence[ChatHistoryMessage] | None = None,
    ) -> str:
        history_text = ""
        if history:
            history_text = "Recent conversation:\n" + "\n".join(
                f"{message.role}: {message.content}" for message in history
            )
        prompt_prefix = (
            "Answer using only the context below. If the context does not contain "
            "the answer, say so.\n\n"
        )
        prompt_budget_chars = max(
            self._prompt_min_chars,
            (context_length - max_output_tokens) * self._prompt_chars_per_token,
        )
        fixed_prompt_chars = len(prompt_prefix) + len(history_text) + len(question) + 32
        remaining_context_chars = max(0, prompt_budget_chars - fixed_prompt_chars)
        if len(context) > remaining_context_chars:
            context = context[:remaining_context_chars].rstrip()
        try:
            response = self._client.chat(
                model=self._model,
                messages=[
                    {
                        "role": "user",
                        "content": (
                            f"{prompt_prefix}{history_text}\n\n"
                            f"Context:\n{context}\n\nQuestion: {question}"
                        ),
                    }
                ],
                options={"num_ctx": context_length, "num_predict": max_output_tokens},
            )
        except (ollama.RequestError, ollama.ResponseError) as error:
            raise RuntimeError(
                f"Could not generate an answer with Ollama model {self._model!r}: {error}"
            ) from error
        return response.message.content
