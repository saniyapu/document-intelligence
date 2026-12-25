"""Keyword, semantic and hybrid retrieval over the same document chunks."""

import argparse
import hashlib
import json
import re
import sys
import unicodedata
from pathlib import Path
import numpy as np
from keyword_search import KeywordSearch


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INDEX = PROJECT_ROOT / "data" / "index" / "semantic_index.npz"
DEFAULT_CHUNKS = PROJECT_ROOT / "data" / "processed" / "chunks.jsonl"
NORMALIZATION = "NFKC; replace runs of 3+ periods with a space"


def prepare_embedding_text(text):
    text = unicodedata.normalize("NFKC", text)
    return re.sub(r"\.{3,}", " ", text)


def validate_query(query, top_k):
    if not isinstance(query, str):
        raise TypeError("Query must be a string")
    if len(query) > 2000:
        raise ValueError("Query must not exceed 2,000 characters")
    if isinstance(top_k, bool) or not isinstance(top_k, int):
        raise TypeError("top_k must be an integer")
    if not 1 <= top_k <= 20:
        raise ValueError("top_k must be between 1 and 20")


def reciprocal_rank_fusion(keyword_results, semantic_results, top_k=5):
    candidates = {}

    for method, results in (("keyword", keyword_results),
                            ("semantic", semantic_results)):
        seen = set()

        for rank, chunk in enumerate(results, start=1):
            chunk_id = chunk["chunk_id"]

            # A duplicate result must not receive extra voting weight
            if chunk_id in seen:
                continue
            seen.add(chunk_id)

            if chunk_id not in candidates:
                candidates[chunk_id] = {**chunk,
                                        "retrieval_method": "hybrid",
                                        "rrf_score": 0.0,
                                        "keyword_rank": None,
                                        "semantic_rank": None}

            result = candidates[chunk_id]
            result["rrf_score"] += 1.0 / (60 + rank)
            result[f"{method}_rank"] = rank

    return sorted(candidates.values(),
                  key=lambda result: (-result["rrf_score"], result["chunk_id"]))[:top_k]


class Retriever:
    def __init__(self, index_path=DEFAULT_INDEX, chunks_path=DEFAULT_CHUNKS):
        raw_chunks = Path(chunks_path).read_bytes()
        source_chunks = [json.loads(line)
                         for line in raw_chunks.decode("utf-8").splitlines()
                         if line.strip()]

        with np.load(index_path, allow_pickle=False) as saved:
            self.vectors = saved["embeddings"].copy()
            self.chunk_ids = saved["chunk_ids"].tolist()
            self.chunks = json.loads(saved["chunks_json"].item())
            self.metadata = json.loads(saved["metadata_json"].item())

        if self.metadata["schema_version"] != 1:
            raise ValueError("Unsupported index schema")

        if self.metadata["model_id"] != "intfloat/e5-small-v2":
            raise ValueError("Unexpected embedding model")

        if self.metadata["text_normalization"] != NORMALIZATION:
            raise ValueError("Index text normalization does not match")

        if self.metadata["query_prefix"] != "query: ":
            raise ValueError("Unexpected query prefix")

        if self.metadata["document_prefix"] != "passage: ":
            raise ValueError("Unexpected passage prefix")

        if not self.metadata["normalized_embeddings"]:
            raise ValueError("Index requires normalized embeddings")

        digest = hashlib.sha256(raw_chunks).hexdigest()
        if digest != self.metadata["chunks_sha256"]:
            raise ValueError("Chunks changed: rebuild the semantic index")

        if source_chunks != self.chunks:
            raise ValueError("Stored chunks differ from the source chunks")

        expected_ids = [chunk["chunk_id"] for chunk in self.chunks]
        if self.chunk_ids != expected_ids:
            raise ValueError("Index chunk order does not match")

        if not expected_ids or len(set(expected_ids)) != len(expected_ids):
            raise ValueError("Chunk IDs are empty or duplicated")

        expected_shape = (len(self.chunks), 384)
        if self.vectors.shape != expected_shape:
            raise ValueError(f"Expected embedding shape {expected_shape}")

        if self.metadata["chunk_count"] != len(self.chunks):
            raise ValueError("Index chunk count does not match")

        if self.metadata["embedding_dimension"] != 384:
            raise ValueError("Unexpected embedding dimension")

        if not np.isfinite(self.vectors).all():
            raise ValueError("Index contains non-finite values")

        if not np.allclose(np.linalg.norm(self.vectors, axis=1), 1.0, atol=1e-5):
            raise ValueError("Index vectors are not unit-normalized")

        self.keyword = KeywordSearch(chunks_path)
        self.model = None

    def semantic_search(self, query, top_k=5):
        validate_query(query, top_k)

        if not re.search(r"\w", query):
            return []

        if self.model is None:
            # Import lazily: keyword search does not need the model
            from sentence_transformers import SentenceTransformer

            self.model = SentenceTransformer(self.metadata["model_id"],
                                             revision=self.metadata["model_revision"],
                                             device="cpu",
                                             trust_remote_code=False,
                                             model_kwargs={"use_safetensors": True})

        query_text = "query: " + prepare_embedding_text(query)

        token_count = len(self.model.tokenizer(query_text,
                                               truncation=False,
                                               add_special_tokens=True)["input_ids"])

        if token_count > self.model.max_seq_length:
            raise ValueError("Query exceeds the model token limit")

        vector = self.model.encode([query_text],
                                   normalize_embeddings=True,
                                   convert_to_numpy=True,
                                   show_progress_bar=False)[0]

        scores = self.vectors @ vector

        if not np.isfinite(scores).all():
            raise ValueError("Non-finite similarity scores")

        positions = np.argsort(-scores, kind="stable")[:top_k]

        return [{**self.chunks[int(position)],
                 "retrieval_method": "semantic",
                 "semantic_score": float(scores[position])}
                 for position in positions]

    def search(self, query, method="hybrid", top_k=5):
        validate_query(query, top_k)

        if method == "keyword":
            return self.keyword.search(query, top_k)

        if method == "semantic":
            return self.semantic_search(query, top_k)

        if method == "hybrid":
            return reciprocal_rank_fusion(self.keyword.search(query, top_k=20),
                                          self.semantic_search(query, top_k=20),
                                          top_k=top_k)

        raise ValueError("Method must be keyword, semantic or hybrid")

    def close(self):
        self.keyword.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query")
    parser.add_argument("--method",
                        choices=("keyword", "semantic", "hybrid"),
                        default="hybrid")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--index", type=Path, default=DEFAULT_INDEX)
    parser.add_argument("--chunks", type=Path, default=DEFAULT_CHUNKS)
    args = parser.parse_args()

    try:
        with Retriever(args.index, args.chunks) as retriever:
            results = retriever.search(args.query, args.method, args.top_k)

        for rank, result in enumerate(results, start=1):
            print(f"\n[{rank}] {result['filename']} "
                  f"— PDF page {result['pdf_page']}")
            print("Chunk:", result["chunk_id"])
            print("Method:", result["retrieval_method"])

            if args.method == "hybrid":
                print("Keyword rank:", result["keyword_rank"])
                print("Semantic rank:", result["semantic_rank"])
                print(f"RRF score: {result['rrf_score']:.6f}")
            elif args.method == "semantic":
                print(f"Cosine similarity: {result['semantic_score']:.4f}")
            else:
                print(f"Keyword score: {result['keyword_score']:.6f}")

            print(f"Source: {result['source_url']}#page={result['pdf_page']}")
            print(result["text"])
            print("-" * 60)

        if not results:
            print("No results.")

        print("\nRanking scores are not confidence probabilities.")
        return 0

    except Exception as error:
        print(f"FAILED: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
