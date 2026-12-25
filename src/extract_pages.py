"""Extract page-level text while preserving document provenance."""

import hashlib
import json
import os
import sys
import tempfile
import unicodedata
from pathlib import Path
from pypdf import PdfReader


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DOCUMENT_DIR = PROJECT_ROOT / "data" / "documents"
MANIFEST_PATH = DOCUMENT_DIR / "manifest.json"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"
OUTPUT_PATH = OUTPUT_DIR / "pages.jsonl"


def normalise_text(text):
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\x00", "")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    return "\n".join(line.rstrip() for line in text.split("\n")).strip()


def extract_document(document):
    filename = document["filename"]

    if Path(filename).name != filename:
        raise ValueError(f"Invalid document filename: {filename}")

    path = DOCUMENT_DIR / filename
    digest = hashlib.sha256(path.read_bytes()).hexdigest()

    if digest != document["sha256"]:
        raise ValueError(f"{filename}: file differs from its manifest")

    reader = PdfReader(path)

    if reader.is_encrypted:
        raise ValueError(f"{filename}: encrypted PDFs are unsupported")

    if len(reader.pages) != document["page_count"]:
        raise ValueError(f"{filename}: page count differs from manifest")

    records = []

    for page_number, page in enumerate(reader.pages, start=1):
        text = normalise_text(page.extract_text() or "")

        records.append({"page_id": f"{document['document_id']}:p{page_number:03d}",
                        "document_id": document["document_id"],
                        "document_title": document["title"],
                        "filename": filename,
                        "source_url": document["url"],
                        "document_sha256": digest,
                        "pdf_page": page_number,
                        "text": text,
                        "character_count": len(text),
                        "low_text": len(text) < 40})

    if not any(record["text"] for record in records):
        raise ValueError(f"{filename}: no text could be extracted")

    return records


def main():
    temporary_path = None

    try:
        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        documents = manifest["documents"]

        if not documents:
            raise ValueError("Manifest contains no documents")

        document_ids = [document["document_id"] for document in documents]

        if len(document_ids) != len(set(document_ids)):
            raise ValueError("Manifest contains duplicate document IDs")

        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

        total_pages = 0
        total_characters = 0
        total_low_text = 0

        with tempfile.NamedTemporaryFile(mode="w",
                                         encoding="utf-8",
                                         dir=OUTPUT_DIR,
                                         suffix=".jsonl",
                                         delete=False) as output:
            temporary_path = Path(output.name)

            for document in documents:
                records = extract_document(document)

                for record in records:
                    output.write(json.dumps(record, ensure_ascii=False) + "\n")

                characters = sum(r["character_count"] for r in records)
                low_text = sum(r["low_text"] for r in records)

                total_pages += len(records)
                total_characters += characters
                total_low_text += low_text

                print(f"EXTRACTED: {document['filename']} — "
                      f"{len(records)} pages, {characters:,} characters, "
                      f"{low_text} low-text pages",
                      flush=True)

        os.replace(temporary_path, OUTPUT_PATH)

    except Exception as error:
        print(f"FAILED: {error}", file=sys.stderr)
        return 1

    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)

    print(f"SUCCESS: {total_pages} pages, "
          f"{total_characters:,} characters.")
    print(f"Low-text pages requiring inspection: {total_low_text}")
    print(f"Saved: {OUTPUT_PATH}")
    print("Citation pages use PDF page positions, starting at 1.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
