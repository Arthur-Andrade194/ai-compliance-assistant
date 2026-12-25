"""Build, save and reuse the searchable DORA index.

This module does not import Streamlit, so build_index.py and the tests can use it.
"""

import hashlib
import json
import logging
import os
import re
import zipfile
from pathlib import Path

import numpy as np
from pypdf import PdfReader


logger = logging.getLogger(__name__)

PROJECT_DIR = Path(__file__).resolve().parent
PDF_PATH = PROJECT_DIR / "documents" / "DORA.pdf"
INDEX_PATH = PROJECT_DIR / ".index" / "dora.npz"

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
EMBEDDING_MODEL = "text-embedding-3-small"
EMBEDDING_BATCH_SIZE = 64


def split_text_into_chunks(text, page_number, source_reference, source_type,
                           chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    """Split a text section into overlapping chunks with legal source metadata."""
    chunks = []
    start = 0

    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunk_text = text[start:end].strip()

        if chunk_text:
            chunks.append(
                {
                    "text": chunk_text,
                    "page": page_number,
                    "source_reference": source_reference,
                    "source_type": source_type,
                }
            )

        if end == len(text):
            break

        start = end - overlap

    return chunks


def create_document_chunks(pages):
    """Create chunks while tracking Article and Recital headings across PDF pages."""
    all_chunks = []
    current_article = None
    current_recital = None
    last_recital = 0
    article_heading = re.compile(r"^\s*Article\s+(\d+[A-Za-z]?)\s*$", re.IGNORECASE)
    # The PDF puts the Recital text on the same line as its number, and page
    # footnotes look identical: "(3) The ESRB..." vs "(3) Position of the...".
    # Recitals are therefore only accepted in strict numerical order.
    numbered_line = re.compile(r"^\s*\((\d{1,3})\)(?:\s|$)")
    recitals_end = re.compile(r"^\s*HAVE ADOPTED THIS REGULATION")

    for page_number, page_text in enumerate(pages, start=1):
        if not page_text.strip():
            continue

        sections = []
        section_lines = []
        in_footnotes = False

        def save_section():
            section_text = "\n".join(section_lines).strip()
            if section_text:
                if current_article:
                    source_type = "article"
                    source_reference = f"Article {current_article}"
                elif current_recital and not in_footnotes:
                    source_type = "recital"
                    source_reference = f"Recital {current_recital}"
                else:
                    source_type = "unidentified"
                    source_reference = "Unidentified section"

                sections.append(
                    (section_text, source_reference, source_type)
                )

        for line in page_text.splitlines():
            article_match = article_heading.match(line)
            number_match = None
            if current_article is None and not in_footnotes:
                number_match = numbered_line.match(line)

            if article_match:
                save_section()
                section_lines = []
                current_article = article_match.group(1)
                current_recital = None
                section_lines.append(line)
            elif number_match and int(number_match.group(1)) == last_recital + 1:
                save_section()
                section_lines = []
                last_recital += 1
                current_recital = str(last_recital)
                section_lines.append(line)
            elif number_match and current_recital:
                # Out of sequence: the footnotes, which run to the end of the page.
                save_section()
                section_lines = [line]
                in_footnotes = True
            elif current_recital and recitals_end.match(line):
                save_section()
                section_lines = [line]
                current_recital = None
            else:
                section_lines.append(line)

        save_section()

        for section_text, source_reference, source_type in sections:
            all_chunks.extend(
                split_text_into_chunks(
                    section_text,
                    page_number,
                    source_reference,
                    source_type,
                )
            )

    return all_chunks


def generate_embeddings(client, chunks):
    """Generate an embedding vector for each chunk, in batches."""
    vectors = []

    for start in range(0, len(chunks), EMBEDDING_BATCH_SIZE):
        batch = chunks[start : start + EMBEDDING_BATCH_SIZE]
        texts = [chunk["text"] for chunk in batch]

        response = client.embeddings.create(
            model=EMBEDDING_MODEL,
            input=texts,
        )

        vectors.extend(item.embedding for item in response.data)

    return vectors


def read_pdf_pages(pdf_path):
    """Return the extracted text of each page of the PDF."""
    if not pdf_path.is_file():
        raise FileNotFoundError(
            "DORA PDF not found. Make sure documents/DORA.pdf is committed to GitHub."
        )

    if pdf_path.stat().st_size == 0:
        raise ValueError("The DORA PDF file is empty.")

    with pdf_path.open("rb") as pdf_file:
        reader = PdfReader(pdf_file)
        pages = [page.extract_text() or "" for page in reader.pages]

    if not any(page.strip() for page in pages):
        raise ValueError("The official DORA PDF contains no extractable text.")

    return pages


def index_fingerprint(chunks):
    """Identify the embedding model and the exact chunks an index was built from.

    Hashing the chunks themselves means that a new PDF, new chunk settings or a
    change to the chunking code all produce a different fingerprint.
    """
    payload = json.dumps([EMBEDDING_MODEL, chunks], sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def load_saved_embeddings(index_path, fingerprint, chunk_count):
    """Return the saved embeddings, or None if they are missing, stale or unreadable."""
    try:
        with np.load(index_path, allow_pickle=False) as saved:
            if saved["fingerprint"].item() != fingerprint:
                return None
            embeddings = saved["embeddings"]
    except FileNotFoundError:
        return None
    except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile) as error:
        logger.warning("Ignoring unreadable index %s: %s", index_path, error)
        return None

    if embeddings.ndim != 2 or len(embeddings) != chunk_count:
        return None

    return embeddings


def save_embeddings(index_path, fingerprint, embeddings):
    """Save the embeddings, replacing any earlier index in one step."""
    index_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = index_path.with_name(f"{index_path.name}.{os.getpid()}.tmp")

    with temporary_path.open("wb") as index_file:
        np.savez(index_file, fingerprint=fingerprint, embeddings=embeddings)

    os.replace(temporary_path, index_path)


def load_or_build_index(client):
    """Return the DORA index, calling the embeddings API only if no saved index fits."""
    pages = read_pdf_pages(PDF_PATH)
    chunks = create_document_chunks(pages)
    if not chunks:
        raise ValueError("No text chunks could be created from the DORA PDF.")

    fingerprint = index_fingerprint(chunks)
    embeddings = load_saved_embeddings(INDEX_PATH, fingerprint, len(chunks))
    reused = embeddings is not None

    if not reused:
        embeddings = np.array(generate_embeddings(client, chunks), dtype=np.float32)
        try:
            save_embeddings(INDEX_PATH, fingerprint, embeddings)
        except OSError as error:
            # The app still works without a saved index; the next start pays again.
            logger.warning("Could not save the index to %s: %s", INDEX_PATH, error)

    return {
        "document_name": "Regulation (EU) 2022/2554 (DORA)",
        "document_pages": len(pages),
        "document_chunks": chunks,
        "document_embeddings": embeddings,
        "reused": reused,
    }
