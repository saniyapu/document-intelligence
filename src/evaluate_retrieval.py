"""Evaluate retrieval evidence hits without scoring generated answers."""

import argparse
import hashlib
import json
import os
import re
import statistics
import sys
import tempfile
import time
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from retrieval import Retriever


PROJECT_ROOT = Path(__file__).resolve().parent.parent
METHODS = ("keyword", "semantic", "hybrid")


def normalise(text):
    return re.sub(r"\s+",
                  " ",
                  unicodedata.normalize("NFKC", text)).strip().casefold()


def is_evidence_hit(result, evidence):
    return any(result["page_id"] == item["page_id"] and normalise(item["anchor"]) in normalise(result["text"])
               for item in evidence)


def evaluate(retriever, cases):
    records = []
    summaries = {}

    # Load and warm the model before measuring individual queries
    # Setup time is reported separately
    retriever.semantic_search("retrieval readiness", top_k=1)

    for method in METHODS:
        method_records = []

        for case in cases:
            started = time.perf_counter()
            results = retriever.search(case["question"],
                                       method=method,
                                       top_k=5)
            elapsed_ms = (time.perf_counter() - started) * 1000

            hits = [is_evidence_hit(result, case["evidence"])
                    for result in results]

            first_hit_rank = next((rank for rank, hit in enumerate(hits, start=1) if hit),
                                  None)

            record = {"case_id": case["id"],
                      "question": case["question"],
                      "answerable": case["answerable"],
                      "method": method,
                      "elapsed_ms": round(elapsed_ms, 3),
                      "first_evidence_hit_rank": (first_hit_rank if case["answerable"] else None),
                      "hit_at_1": (any(hits[:1]) if case["answerable"] else None),
                      "hit_at_3": (any(hits[:3]) if case["answerable"] else None),
                      "hit_at_5": (any(hits[:5]) if case["answerable"] else None),
                      "reciprocal_rank_at_5": ((1.0 / first_hit_rank if first_hit_rank else 0.0)
                                               if case["answerable"] else None),
                                               "results": results}

            records.append(record)
            method_records.append(record)

        answerable = [record for record in method_records if record["answerable"]]

        summaries[method] = {"answerable_questions": len(answerable),
                             "unsupported_questions": len(method_records) - len(answerable),
                             "evidence_hit_at_1": statistics.mean(record["hit_at_1"] for record in answerable),
                             "evidence_hit_at_3": statistics.mean(record["hit_at_3"] for record in answerable),
                             "evidence_hit_at_5": statistics.mean(record["hit_at_5"] for record in answerable),
                             "mrr_at_5": statistics.mean(record["reciprocal_rank_at_5"] for record in answerable),
                             "median_query_ms": statistics.median(record["elapsed_ms"] for record in method_records)}

    return summaries, records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--questions",
                        type=Path,
                        default=PROJECT_ROOT / "evaluation" / "questions.json")
    parser.add_argument("--index",
                        type=Path,
                        default=PROJECT_ROOT / "data" / "index" / "semantic_index.npz")
    parser.add_argument("--chunks",
                        type=Path,
                        default=PROJECT_ROOT / "data" / "processed" / "chunks.jsonl")
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    parser.add_argument("--output-dir",
                        type=Path,
                        default=PROJECT_ROOT / "reports")
    args = parser.parse_args()
    temporary_path = None

    try:
        question_bytes = args.questions.read_bytes()
        dataset = json.loads(question_bytes.decode("utf-8"))

        if dataset["schema_version"] != 1:
            raise ValueError("Unsupported evaluation schema")

        cases = [case for case in dataset["cases"]
                 if case["split"] == args.split]

        if not cases or not any(case["answerable"] for case in cases):
            raise ValueError("Selected split needs answerable questions")

        ids = [case["id"] for case in cases]
        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate evaluation case IDs")

        for case in cases:
            if case["answerable"] and not case["evidence"]:
                raise ValueError(f"{case['id']}: missing evidence")

            if not case["answerable"] and case["evidence"]:
                raise ValueError(f"{case['id']}: unexpected evidence")

        started = time.perf_counter()

        with Retriever(args.index, args.chunks) as retriever:
            # Include model loading in setup, outside query timing
            retriever.semantic_search("model initialization", top_k=1)
            setup_seconds = time.perf_counter() - started

            summaries, records = evaluate(retriever, cases)
            index_metadata = retriever.metadata

        report = {"schema_version": 1,
                  "generated_at_utc": datetime.now(timezone.utc).isoformat(),
                  "split": args.split,
                  "question_count": len(cases),
                  "questions_sha256": hashlib.sha256(question_bytes).hexdigest(),
                  "chunks_sha256": index_metadata["chunks_sha256"],
                  "model_id": index_metadata["model_id"],
                  "model_revision": index_metadata["model_revision"],
                  "setup_seconds": round(setup_seconds, 3),
                  "metric_definition": ("A hit requires a retrieved chunk on the annotated page "
                                        "containing its normalized evidence anchor. "
                                        "These metrics do not establish complete answer support."),
                                        "limitations": ["Small assistant-authored dataset with limited annotations.",
                                                        "Other valid evidence may exist outside annotated anchors.",
                                                        "Unsupported questions are diagnostic only: retrieval "
                                                        "does not yet implement answerability or abstention.",
                                                        "Timings are warm, sequential Colab measurements, "
                                                        "not production latency benchmarks."],
                                                        "summary": summaries,
                                                        "records": records}

        args.output_dir.mkdir(parents=True, exist_ok=True)
        output_path = args.output_dir / f"retrieval_{args.split}.json"

        with tempfile.NamedTemporaryFile(mode="w",
                                         encoding="utf-8",
                                         dir=args.output_dir,
                                         suffix=".json",
                                         delete=False) as output:
             temporary_path = Path(output.name)
             json.dump(report, output, indent=2, ensure_ascii=False, allow_nan=False)
             output.write("\n")

        os.replace(temporary_path, output_path)

    except Exception as error:
        print(f"FAILED: {error}", file=sys.stderr)
        return 1

    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)

    print(f"Split: {args.split} | Questions: {len(cases)}")

    for method, summary in summaries.items():
        print(f"{method}: "
              f"Hit@1={summary['evidence_hit_at_1']:.0%}, "
              f"Hit@3={summary['evidence_hit_at_3']:.0%}, "
              f"Hit@5={summary['evidence_hit_at_5']:.0%}, "
              f"MRR@5={summary['mrr_at_5']:.3f}, "
              f"median={summary['median_query_ms']:.1f} ms")

    print(f"Saved: {output_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
