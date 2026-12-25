"""Build overlapping text chunks without crossing PDF page boundaries."""

import json
import os
import re
import sys
import tempfile
from collections import Counter
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "processed"
INPUT_PATH = DATA_DIR / "pages.jsonl"
OUTPUT_PATH = DATA_DIR / "chunks.jsonl"

CHUNK_WORDS = 100
OVERLAP_WORDS = 20


def chunk_text(text, chunk_words=CHUNK_WORDS, overlap_words=OVERLAP_WORDS):
    if chunk_words <= 0:
        raise ValueError("chunk_words must be positive")

    if not 0 <= overlap_words < chunk_words:
        raise ValueError("overlap_words must be between 0 and chunk_words - 1")

    words = list(re.finditer(r"\S+", text))
    start = 0

    while start < len(words):
        end = min(start + chunk_words, len(words))
        char_start = words[start].start()
        char_end = words[end - 1].end()

        yield {"text": text[char_start:char_end],
               "word_count": end - start,
               "char_start": char_start,
               "char_end": char_end}

        if end == len(words):
            break

        start = end - overlap_words


def main():
    temporary_path = None

    try:
        document_counts = Counter()
        page_ids = set()
        total_chunks = 0
        empty_pages = 0

        with INPUT_PATH.open(encoding="utf-8") as source:
            with tempfile.NamedTemporaryFile(mode="w",
                                             encoding="utf-8",
                                             dir=DATA_DIR,
                                             suffix=".jsonl",
                                             delete=False,) as output:
                temporary_path = Path(output.name)

                for line_number, line in enumerate(source, start=1):
                    page = json.loads(line)
                    page_id = page["page_id"]

                    if page_id in page_ids:
                        raise ValueError(f"Duplicate page ID: {page_id}")

                    page_ids.add(page_id)
                    text = page["text"]

                    if len(text) != page["character_count"]:
                        raise ValueError(f"Character count mismatch on input line {line_number}")

                    chunks = list(chunk_text(text))

                    if not chunks:
                        empty_pages += 1

                    for number, chunk in enumerate(chunks, start=1):
                        record = {"chunk_id": f"{page_id}:c{number:03d}",
                                  "page_id": page_id,
                                  "document_id": page["document_id"],
                                  "document_title": page["document_title"],
                                  "filename": page["filename"],
                                  "source_url": page["source_url"],
                                  "document_sha256": page["document_sha256"],
                                  "pdf_page": page["pdf_page"],
                                  "chunk_number": number,
                                  "chunk_words": CHUNK_WORDS,
                                  "overlap_words": OVERLAP_WORDS,
                                  **chunk}

                        output.write(json.dumps(record, ensure_ascii=False) + "\n")

                        total_chunks += 1
                        document_counts[page["document_id"]] += 1

        if not page_ids or total_chunks == 0:
            raise ValueError("No pages or chunks were produced")

        os.replace(temporary_path, OUTPUT_PATH)

    except Exception as error:
        print(f"FAILED: {error}", file=sys.stderr)
        return 1

    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)

    for document_id, count in sorted(document_counts.items()):
        print(f"CHUNKED: {document_id} — {count} chunks")

    print(f"SUCCESS: {len(page_ids)} pages → {total_chunks} chunks")
    print(f"Settings: {CHUNK_WORDS} words, {OVERLAP_WORDS}-word overlap")
    print(f"Pages without text: {empty_pages}")
    print(f"Saved: {OUTPUT_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
