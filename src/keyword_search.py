"""Search document chunks using SQLite FTS5 and BM25 ranking."""

import argparse
import json
import re
import sqlite3
import sys
import unicodedata
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
CHUNKS_PATH = PROJECT_ROOT / "data" / "processed" / "chunks.jsonl"

STOP_WORDS = frozenset({"a", "an", "the", "and", "or",
                        "am", "is", "are", "was", "were", "be", "been", "being",
                        "do", "does", "did", "have", "has", "had",
                        "what", "which", "who", "whom", "whose",
                        "how", "why", "when", "where",
                        "can", "could", "would", "should",
                        "please", "tell", "me", "about",
                        "of", "to", "in", "on", "at", "for", "from", "with", "by"})


def normalise_for_search(text):
    # Normalize ligatures such as ﬁ into ordinary letters.
    # Original chunk text and citation offsets remain unchanged.
    return unicodedata.normalize("NFKC", text).casefold()


def query_terms(query):
    tokens = re.findall(r"[^\W_]+", normalise_for_search(query))
    return list(dict.fromkeys(token for token in tokens if token not in STOP_WORDS))


class KeywordSearch:
    def __init__(self, chunks_path=CHUNKS_PATH):
        self.connection = sqlite3.connect(":memory:")
        self.chunks = {}

        try:
            self.connection.execute(
                """
                CREATE VIRTUAL TABLE search_index USING fts5(
                    chunk_id UNINDEXED,
                    text,
                    tokenize='unicode61'
                )
                """)

            with Path(chunks_path).open(encoding="utf-8") as source:
                for line in source:
                    chunk = json.loads(line)
                    chunk_id = chunk["chunk_id"]

                    if chunk_id in self.chunks:
                        raise ValueError(f"Duplicate chunk ID: {chunk_id}")

                    if not chunk["text"].strip():
                        raise ValueError(f"Empty chunk: {chunk_id}")

                    self.chunks[chunk_id] = chunk

                    self.connection.execute(
                        "INSERT INTO search_index(chunk_id, text) VALUES (?, ?)",
                        (chunk_id, normalise_for_search(chunk["text"])))

            if not self.chunks:
                raise ValueError("No chunks found")

            self.connection.commit()

        except Exception:
            self.connection.close()
            raise

    def search(self, query, top_k=5):
        if not isinstance(query, str):
            raise TypeError("Query must be a string")

        if len(query) > 2000:
            raise ValueError("Query must not exceed 2,000 characters")

        if isinstance(top_k, bool) or not isinstance(top_k, int):
            raise TypeError("top_k must be an integer")

        if not 1 <= top_k <= 20:
            raise ValueError("top_k must be between 1 and 20")

        terms = query_terms(query)

        if not terms:
            return []

        match_query = " OR ".join(f'"{term}"' for term in terms)

        rows = self.connection.execute(
            """
            SELECT chunk_id, bm25(search_index) AS rank_score
            FROM search_index
            WHERE search_index MATCH ?
            ORDER BY rank_score ASC, chunk_id ASC
            LIMIT ?
            """,
            (match_query, top_k)).fetchall()

        return [{**self.chunks[chunk_id],
                 "retrieval_method": "keyword",
                 "keyword_score": -float(rank_score)}
                 for chunk_id, rank_score in rows]

    def close(self):
        self.connection.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query", help="Question or search terms")
    parser.add_argument("--top-k", type=int, default=5)
    arguments = parser.parse_args()

    try:
        with KeywordSearch() as searcher:
            results = searcher.search(arguments.query,
                                      top_k=arguments.top_k)

        print(f"Search terms: {', '.join(query_terms(arguments.query))}")

        if not results:
            print("No keyword matches found.")
            return 0

        for position, result in enumerate(results, start=1):
            print(f"\n[{position}] {result['filename']} "
                  f"— PDF page {result['pdf_page']}")
            print(f"Chunk: {result['chunk_id']}")
            print(f"Keyword score: {result['keyword_score']:.6f}")
            print(f"Source: {result['source_url']}"
                  f"#page={result['pdf_page']}")
            print(result["text"])
            print("-" * 60)

        print("\nScores indicate ranking, not answer confidence.")
        return 0

    except Exception as error:
        print(f"FAILED: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
