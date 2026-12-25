"""Test keyword retrieval using a small, isolated document fixture."""

import json
import tempfile
import unittest
from pathlib import Path
from keyword_search import KeywordSearch, query_terms


class KeywordSearchTests(unittest.TestCase):
    def setUp(self):
        temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(temporary_directory.cleanup)

        path = Path(temporary_directory.name) / "chunks.jsonl"

        records = [{"chunk_id": "example:p001:c001",
                    "text": "Confabulation can produce false information.",
                    "pdf_page": 1,
                    "filename": "example.pdf"},
                    {"chunk_id": "example:p002:c001",
                     "text": "Governance establishes organizational responsibilities.",
                     "pdf_page": 2,
                     "filename": "example.pdf"},
                     {"chunk_id": "example:p003:c001",
                      "text": "Assess ﬁnancial risk before deployment.",
                      "pdf_page": 3,
                      "filename": "example.pdf"}]

        path.write_text("\n".join(json.dumps(record) for record in records) + "\n",
                        encoding="utf-8")

        self.searcher = KeywordSearch(path)
        self.addCleanup(self.searcher.close)

    def test_question_and_keyword_return_same_results(self):
        question_results = self.searcher.search("What is confabulation?")
        keyword_results = self.searcher.search("confabulation")

        self.assertEqual(question_results, keyword_results)
        self.assertEqual(len(question_results), 1)
        self.assertEqual(question_results[0]["chunk_id"],
                         "example:p001:c001")

    def test_ligature_matching_preserves_original_text(self):
        results = self.searcher.search("financial")

        self.assertEqual(len(results), 1)
        self.assertIn("ﬁnancial", results[0]["text"])
        self.assertEqual(results[0]["pdf_page"], 3)

    def test_empty_and_unmatched_queries(self):
        for query in ("", "?!", "what is the", "zzzzunmatchedterm"):
            with self.subTest(query=query):
                self.assertEqual(self.searcher.search(query), [])

    def test_query_operators_are_treated_as_text(self):
        results = self.searcher.search('"confabulation" OR risk*')

        self.assertEqual({result["chunk_id"] for result in results},
                         {"example:p001:c001", "example:p003:c001"})

    def test_invalid_inputs(self):
        for query in (None, 123):
            with self.subTest(query=query):
                with self.assertRaises(TypeError):
                    self.searcher.search(query)

        with self.assertRaises(ValueError):
            self.searcher.search("x" * 2001)

        for top_k in (0, -1, 21):
            with self.subTest(top_k=top_k):
                with self.assertRaises(ValueError):
                    self.searcher.search("risk", top_k=top_k)

        for top_k in (True, 1.5, "3"):
            with self.subTest(top_k=top_k):
                with self.assertRaises(TypeError):
                    self.searcher.search("risk", top_k=top_k)

    def test_terms_preserve_negation_and_remove_duplicates(self):
        self.assertEqual(query_terms("What is NOT safe? Safe!"),
                         ["not", "safe"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
