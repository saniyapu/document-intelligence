"""Validate evaluation questions against source pages and searchable chunks."""

import hashlib
import json
import os
import re
import sys
import tempfile
import unicodedata
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
QUESTIONS_PATH = PROJECT_ROOT / "evaluation" / "questions.json"
PAGES_PATH = PROJECT_ROOT / "data" / "processed" / "pages.jsonl"
CHUNKS_PATH = PROJECT_ROOT / "data" / "processed" / "chunks.jsonl"
REPORT_PATH = PROJECT_ROOT / "reports" / "evaluation_validation.json"


def normalise(text):
    return re.sub(r"\s+",
                  " ",
                  unicodedata.normalize("NFKC", text)).strip().casefold()


def read_jsonl(path):
    return [json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]


def validate():
    dataset = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))

    if dataset["schema_version"] != 1:
        raise ValueError("Unsupported evaluation schema")

    cases = dataset["cases"]
    if not cases:
        raise ValueError("Evaluation set is empty")

    page_records = read_jsonl(PAGES_PATH)
    pages = {page["page_id"]: page for page in page_records}

    if len(pages) != len(page_records):
        raise ValueError("Duplicate source page IDs")

    chunks = read_jsonl(CHUNKS_PATH)
    if not chunks:
        raise ValueError("Chunk dataset is empty")

    if len({chunk["chunk_id"] for chunk in chunks}) != len(chunks):
        raise ValueError("Duplicate chunk IDs")

    chunks_by_page = defaultdict(list)

    for chunk in chunks:
        page_id = chunk["page_id"]
        if page_id not in pages:
            raise ValueError(f"Chunk references unknown page: {page_id}")
        chunks_by_page[page_id].append(chunk)

    seen_ids = set()
    seen_questions = set()
    counts = Counter()
    anchors_checked = 0

    for case in cases:
        case_id = case["id"]
        question = case["question"]

        if not isinstance(case_id, str) or not case_id.strip():
            raise ValueError("Case ID must be a nonempty string")

        if case_id in seen_ids:
            raise ValueError(f"Duplicate case ID: {case_id}")
        seen_ids.add(case_id)

        if not isinstance(question, str) or not normalise(question):
            raise ValueError(f"{case_id}: empty or invalid question")

        if len(question) > 2000:
            raise ValueError(f"{case_id}: question exceeds input limit")

        question_key = normalise(question)
        if question_key in seen_questions:
            raise ValueError(f"{case_id}: duplicate question")
        seen_questions.add(question_key)

        if case["split"] not in {"dev", "test"}:
            raise ValueError(f"{case_id}: invalid split")

        if type(case["answerable"]) is not bool:
            raise ValueError(f"{case_id}: answerable must be boolean")

        label = "answerable" if case["answerable"] else "unsupported"
        counts[(case["split"], label)] += 1

        evidence = case["evidence"]
        if not isinstance(evidence, list):
            raise ValueError(f"{case_id}: evidence must be a list")

        if not case["answerable"]:
            if evidence or case["reference_answer"] is not None:
                raise ValueError(f"{case_id}: unsupported case must have empty evidence and a null reference answer")
            continue

        reference = case["reference_answer"]
        if not isinstance(reference, str) or not reference.strip():
            raise ValueError(f"{case_id}: missing reference answer")

        if not evidence:
            raise ValueError(f"{case_id}: missing evidence")

        for item in evidence:
            page_id = item["page_id"]
            anchor = normalise(item["anchor"])

            if page_id not in pages:
                raise ValueError(f"{case_id}: unknown page {page_id}")

            if not anchor or anchor not in normalise(pages[page_id]["text"]):
                raise ValueError(f"{case_id}: anchor not found on {page_id}")

            if not any(anchor in normalise(chunk["text"])
                       for chunk in chunks_by_page[page_id]):
                raise ValueError(f"{case_id}: anchor is not contained in a single chunk")

            anchors_checked += 1

    for split in ("dev", "test"):
        for label in ("answerable", "unsupported"):
            if counts[(split, label)] == 0:
                raise ValueError(f"Missing {split} {label} cases")

    return {"status": "PASS",
            "validated_at_utc": datetime.now(timezone.utc).isoformat(),
            "total_cases": len(cases),
            "evidence_anchors_checked": anchors_checked,
            "counts": {split: {label: counts[(split, label)]
                               for label in ("answerable", "unsupported")}
                               for split in ("dev", "test")},
                               "input_sha256": {str(path.relative_to(PROJECT_ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                                                for path in (QUESTIONS_PATH, PAGES_PATH, CHUNKS_PATH)},
                                                "limitations": ["Anchor checks do not prove reference-answer completeness.",
                                                                "Unsupported labels require content review; they are not established automatically by this validator.",
                                                                "This is a small assistant-authored evaluation set."]}


def main():
    temporary_path = None

    try:
        report = validate()
        REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

        with tempfile.NamedTemporaryFile(mode="w",
                                         encoding="utf-8",
                                         dir=REPORT_PATH.parent,
                                         suffix=".json",
                                         delete=False) as output:
            temporary_path = Path(output.name)
            json.dump(report, output, indent=2)
            output.write("\n")

        os.replace(temporary_path, REPORT_PATH)

    except Exception as error:
        print(f"FAILED: {error}", file=sys.stderr)
        return 1

    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)

    print(f"PASS: {report['total_cases']} evaluation cases")
    print(f"PASS: {report['evidence_anchors_checked']} anchors found on source pages and in searchable chunks")

    for split, counts in report["counts"].items():
        print(f"{split}: {counts['answerable']} answerable, "
              f"{counts['unsupported']} unsupported")

    print(f"Saved: {REPORT_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
