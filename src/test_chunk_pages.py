"""Test chunking behaviour and validate the generated chunk dataset."""

import json
import re
import unittest
from collections import defaultdict
from chunk_pages import (CHUNK_WORDS,
                         DATA_DIR,
                         OVERLAP_WORDS,
                         chunk_text)


class ChunkTextTests(unittest.TestCase):
    def test_empty_text(self):
        self.assertEqual(list(chunk_text(" \n\t ")), [])

    def test_short_text_preserves_spacing(self):
        text = "  First word.\n\nSecond paragraph.  "
        chunks = list(chunk_text(text))

        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0]["text"],
                         "First word.\n\nSecond paragraph.")
        self.assertEqual(text[chunks[0]["char_start"]:chunks[0]["char_end"]],
                         chunks[0]["text"])

    def test_overlap_and_final_word(self):
        text = " ".join(f"word{i}" for i in range(12))
        chunks = list(chunk_text(text, chunk_words=5, overlap_words=2))

        self.assertEqual([chunk["text"].split() for chunk in chunks],
                         [["word0", "word1", "word2", "word3", "word4"],
                          ["word3", "word4", "word5", "word6", "word7"],
                          ["word6", "word7", "word8", "word9", "word10"],
                          ["word9", "word10", "word11"]])

    def test_invalid_settings(self):
        for size, overlap in [(0, 0), (-1, 0), (5, -1), (5, 5)]:
            with self.subTest(size=size, overlap=overlap):
                with self.assertRaises(ValueError):
                    list(chunk_text("example", size, overlap))


class GeneratedDatasetTests(unittest.TestCase):
    def test_chunk_integrity_and_page_coverage(self):
        with (DATA_DIR / "pages.jsonl").open(encoding="utf-8") as source:
            page_records = [json.loads(line) for line in source]

        pages = {page["page_id"]: page for page in page_records}
        self.assertEqual(len(pages), len(page_records))
        self.assertTrue(pages)

        with (DATA_DIR / "chunks.jsonl").open(encoding="utf-8") as source:
            chunks = [json.loads(line) for line in source]

        self.assertTrue(chunks)
        self.assertEqual(len({chunk["chunk_id"] for chunk in chunks}),
                         len(chunks))

        grouped = defaultdict(list)

        for chunk in chunks:
            self.assertIn(chunk["page_id"], pages)
            page = pages[chunk["page_id"]]
            text = page["text"]

            for field in ("document_id",
                          "document_title",
                          "filename",
                          "source_url",
                          "document_sha256",
                          "pdf_page"):
                self.assertEqual(chunk[field], page[field])

            self.assertEqual(chunk["chunk_words"], CHUNK_WORDS)
            self.assertEqual(chunk["overlap_words"], OVERLAP_WORDS)
            self.assertGreaterEqual(chunk["char_start"], 0)
            self.assertLessEqual(chunk["char_end"], len(text))
            self.assertLess(chunk["char_start"], chunk["char_end"])

            self.assertEqual(text[chunk["char_start"]:chunk["char_end"]],
                             chunk["text"])
            self.assertEqual(len(chunk["text"].split()),
                             chunk["word_count"])
            self.assertLessEqual(chunk["word_count"], CHUNK_WORDS)

            grouped[chunk["page_id"]].append(chunk)

        expected_pages = {page_id
                          for page_id, page in pages.items()
                          if page["text"].strip()}
        self.assertEqual(set(grouped), expected_pages)

        for page_id, page_chunks in grouped.items():
            with self.subTest(page_id=page_id):
                page_chunks.sort(key=lambda chunk: chunk["chunk_number"])
                text = pages[page_id]["text"]
                words = list(re.finditer(r"\S+", text))

                self.assertEqual([chunk["chunk_number"] for chunk in page_chunks],
                                 list(range(1, len(page_chunks) + 1)))
                self.assertEqual(page_chunks[0]["char_start"], words[0].start())
                self.assertEqual(page_chunks[-1]["char_end"], words[-1].end())

                for word in words:
                    self.assertTrue(any(chunk["char_start"] <= word.start()
                                        and chunk["char_end"] >= word.end()
                                        for chunk in page_chunks),
                                        "A source word is missing from all chunks")

                for previous, current in zip(page_chunks, page_chunks[1:]):
                    self.assertGreater(current["char_start"],
                                       previous["char_start"])

                    if OVERLAP_WORDS:
                        self.assertEqual(previous["text"].split()[-OVERLAP_WORDS:],
                                         current["text"].split()[:OVERLAP_WORDS])
                    else:
                        self.assertGreaterEqual(current["char_start"],
                                                previous["char_end"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
