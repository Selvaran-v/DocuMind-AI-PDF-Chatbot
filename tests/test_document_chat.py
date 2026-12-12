import unittest

from document_chat import chunk_text


class ChunkTextTests(unittest.TestCase):
    def test_splits_text_and_preserves_overlap(self) -> None:
        chunks = chunk_text("one two three four five six", chunk_size=14, overlap=4)

        self.assertEqual(chunks, ["one two three", "three four", "four five six"])

    def test_normalizes_whitespace_and_keeps_short_text(self) -> None:
        self.assertEqual(
            chunk_text("  first\n\tsecond   ", chunk_size=20, overlap=2),
            ["first second"],
        )

    def test_large_overlap_does_not_split_words(self) -> None:
        self.assertEqual(
            chunk_text("one two three four", chunk_size=10, overlap=9),
            ["one two", "two three", "three four"],
        )

    def test_rejects_invalid_chunk_configuration(self) -> None:
        with self.assertRaises(ValueError):
            chunk_text("text", chunk_size=0)
        with self.assertRaises(ValueError):
            chunk_text("text", chunk_size=10, overlap=10)


if __name__ == "__main__":
    unittest.main()
