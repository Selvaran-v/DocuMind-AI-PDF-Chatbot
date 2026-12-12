
from __future__ import annotations

import json
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from openai import OpenAI

from document_chat import CHAT_MODEL, EMBEDDING_MODEL

OLLAMA_BASE_URL = "http://127.0.0.1:11434"
OLLAMA_EMBEDDING_MODEL = "nomic-embed-text"
OLLAMA_CHAT_MODEL = "qwen2.5:1.5b"


class OllamaError(RuntimeError):
    pass


class OpenAIProvider:
    def __init__(self, client: OpenAI) -> None:
        self.client = client

    def embed(self, texts: list[str]) -> list[list[float]]:
        response = self.client.embeddings.create(
            model=EMBEDDING_MODEL,
            input=texts
        )
        return [item.embedding for item in response.data]

    def complete(self, messages: list[dict[str, str]]) -> str:
        response = self.client.chat.completions.create(
            model=CHAT_MODEL,
            temperature=0,
            messages=messages,
        )
        answer = response.choices[0].message.content

        if not answer:
            raise ValueError("Empty AI response.")

        return answer


class OllamaProvider:

    def __init__(self, base_url: str = OLLAMA_BASE_URL) -> None:
        self.base_url = base_url.rstrip("/")

    def embed(self, texts: list[str]) -> list[list[float]]:
        response = self._post(
            "/api/embed",
            {
                "model": OLLAMA_EMBEDDING_MODEL,
                "input": texts
            },
        )

        embeddings = response.get("embeddings")

        if not isinstance(embeddings, list):
            raise OllamaError("Invalid embedding response.")

        return embeddings

    def complete(self, messages: list[dict[str, str]]) -> str:
        response = self._post(
            "/api/chat",
            {
                "model": OLLAMA_CHAT_MODEL,
                "messages": messages,
                "stream": False,
                "options": {
                    "temperature": 0,
                    "num_predict": 300
                },
            },
        )

        message = response.get("message")
        answer = message.get("content") if isinstance(message, dict) else None

        if not isinstance(answer, str) or not answer:
            raise OllamaError("Ollama returned an empty answer.")

        return answer

    def _post(
        self,
        path: str,
        payload: dict[str, Any]
    ) -> dict[str, Any]:

        request = Request(
            f"{self.base_url}{path}",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        try:
            with urlopen(request, timeout=300) as response:
                result = json.loads(
                    response.read().decode("utf-8")
                )

        except HTTPError as error:
            detail = error.read().decode(
                "utf-8", errors="replace"
            )
            raise OllamaError(
                f"Ollama error ({error.code}): {detail}"
            ) from error

        except URLError as error:
            raise OllamaError(
                "Cannot connect to Ollama. Start Ollama."
            ) from error

        except (TimeoutError, json.JSONDecodeError, UnicodeDecodeError) as error:
            raise OllamaError(
                f"Ollama request failed: {error}"
            ) from error

        if not isinstance(result, dict):
            raise OllamaError("Invalid Ollama response.")

        if "error" in result:
            raise OllamaError(str(result["error"]))

        return result
