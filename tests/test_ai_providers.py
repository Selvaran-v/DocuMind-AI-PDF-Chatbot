import json
import unittest
from unittest.mock import patch
from urllib.error import URLError

from ai_providers import (
    OLLAMA_CHAT_MODEL,
    OLLAMA_EMBEDDING_MODEL,
    OllamaError,
    OllamaProvider,
)


class OllamaProviderTests(unittest.TestCase):
    @patch("ai_providers.urlopen")
    def test_embed_uses_local_embedding_endpoint(self, mock_urlopen) -> None:
        mock_response = mock_urlopen.return_value.__enter__.return_value
        mock_response.read.return_value = json.dumps(
            {"embeddings": [[0.1, 0.2]]}
        ).encode()

        embeddings = OllamaProvider().embed(["document text"])

        self.assertEqual(embeddings, [[0.1, 0.2]])
        request = mock_urlopen.call_args.args[0]
        self.assertEqual(request.full_url, "http://127.0.0.1:11434/api/embed")
        self.assertEqual(
            json.loads(request.data),
            {"model": OLLAMA_EMBEDDING_MODEL, "input": ["document text"]},
        )

    @patch("ai_providers.urlopen")
    def test_complete_uses_local_chat_endpoint(self, mock_urlopen) -> None:
        mock_response = mock_urlopen.return_value.__enter__.return_value
        mock_response.read.return_value = json.dumps(
            {"message": {"content": "Answer"}}
        ).encode()
        messages = [{"role": "user", "content": "Question"}]

        answer = OllamaProvider().complete(messages)

        self.assertEqual(answer, "Answer")
        request = mock_urlopen.call_args.args[0]
        self.assertEqual(request.full_url, "http://127.0.0.1:11434/api/chat")
        self.assertEqual(
            json.loads(request.data),
            {
                "model": OLLAMA_CHAT_MODEL,
                "messages": messages,
                "stream": False,
                "options": {"temperature": 0},
            },
        )

    @patch("ai_providers.urlopen", side_effect=URLError("connection refused"))
    def test_connection_error_explains_how_to_recover(self, _mock_urlopen) -> None:
        with self.assertRaisesRegex(OllamaError, "Start Ollama"):
            OllamaProvider().embed(["document text"])


if __name__ == "__main__":
    unittest.main()
