"""Download and validate the project's public NIST documents."""

import hashlib
import json
import os
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import Request, urlopen
from pypdf import PdfReader


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DOCUMENT_DIR = PROJECT_ROOT / "data" / "documents"
MANIFEST_PATH = DOCUMENT_DIR / "manifest.json"
MAX_BYTES = 30 * 1024 * 1024

DOCUMENTS = ({"document_id": "nist_ai_rmf_1_0",
              "title": "Artificial Intelligence Risk Management Framework 1.0",
              "filename": "NIST.AI.100-1.pdf",
              "url": "https://nvlpubs.nist.gov/nistpubs/ai/NIST.AI.100-1.pdf"},
              {"document_id": "nist_genai_profile",
               "title": "Generative Artificial Intelligence Profile",
               "filename": "NIST.AI.600-1.pdf",
               "url": "https://nvlpubs.nist.gov/nistpubs/ai/NIST.AI.600-1.pdf"})


def inspect_pdf(path):
    with path.open("rb") as stream:
        if stream.read(5) != b"%PDF-":
            raise ValueError(f"{path.name}: response is not a PDF")

    reader = PdfReader(path)

    if reader.is_encrypted:
        raise ValueError(f"{path.name}: encrypted PDFs are unsupported")

    page_count = len(reader.pages)

    if page_count == 0:
        raise ValueError(f"{path.name}: PDF contains no pages")

    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return page_count, digest


def download_document(document):
    destination = DOCUMENT_DIR / document["filename"]
    temporary_path = None

    try:
        if not destination.exists():
            request = Request(document["url"],
                              headers={"User-Agent": "DocumentIntelligencePortfolio/0.1"})

            with tempfile.NamedTemporaryFile(dir=DOCUMENT_DIR,
                                             suffix=".pdf",
                                             delete=False) as output:
                 temporary_path = Path(output.name)
                 total_bytes = 0
                 
                 with urlopen(request, timeout=60) as response:
                    while chunk := response.read(65536):
                        total_bytes += len(chunk)

                        if total_bytes > MAX_BYTES:
                            raise ValueError("Download exceeds 30 MiB limit")

                        output.write(chunk)

            inspect_pdf(temporary_path)
            os.replace(temporary_path, destination)
            action = "DOWNLOADED"
        else:
            action = "EXISTING"

        page_count, digest = inspect_pdf(destination)

        print(f"{action}: {destination.name} — {page_count} pages", flush=True)

        return {**document,
                "page_count": page_count,
                "size_bytes": destination.stat().st_size,
                "sha256": digest}

    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def main():
    DOCUMENT_DIR.mkdir(parents=True, exist_ok=True)
    manifest_temporary_path = None

    try:
        records = [download_document(document) for document in DOCUMENTS]

        manifest = {"recorded_at_utc": datetime.now(timezone.utc).isoformat(),
                    "documents": records}

        with tempfile.NamedTemporaryFile(mode="w",
                                         encoding="utf-8",
                                         dir=DOCUMENT_DIR,
                                         suffix=".json",
                                         delete=False) as output:
            manifest_temporary_path = Path(output.name)
            json.dump(manifest, output, indent=2)
            output.write("\n")

        os.replace(manifest_temporary_path, MANIFEST_PATH)

    except Exception as error:
        print(f"FAILED: {error}", file=sys.stderr)
        return 1

    finally:
        if manifest_temporary_path is not None:
            manifest_temporary_path.unlink(missing_ok=True)

    print(f"SUCCESS: {len(records)} documents validated.")
    print(f"Manifest: {MANIFEST_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
