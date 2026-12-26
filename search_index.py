"""Build, save and reuse one searchable index per regulation and language.

This module does not import Streamlit, so build_index.py and the tests can use it.
"""

import hashlib
import json
import logging
import os
import zipfile
from pathlib import Path

import numpy as np

from regulations import load_provisions


logger = logging.getLogger(__name__)

PROJECT_DIR = Path(__file__).resolve().parent
INDEX_DIR = PROJECT_DIR / ".index"

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
EMBEDDING_MODEL = "text-embedding-3-small"
EMBEDDING_BATCH_SIZE = 64


def split_text_into_chunks(text, source_reference, title, kind,
                           chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    """Split the text of a provision into overlapping chunks that name their source."""
    chunks = []
    start = 0

    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunk_text = text[start:end].strip()

        if chunk_text:
            chunks.append(
                {
                    "text": chunk_text,
                    "source_reference": source_reference,
                    "title": title,
                    "kind": kind,
                }
            )

        if end == len(text):
            break

        start = end - overlap

    return chunks


def referenced_provisions(regulation):
    """Return the provisions of a regulation in full, in the same form as its chunks."""
    return [
        {
            "text": provision["text"],
            "source_reference": regulation.reference(provision["kind"], provision["number"]),
            "title": provision["title"],
            "kind": provision["kind"],
        }
        for provision in load_provisions(regulation)
    ]


def create_document_chunks(regulation):
    """Create the chunks of a regulation, each from a single Article, Recital or Annex."""
    return [
        chunk
        for provision in referenced_provisions(regulation)
        for chunk in split_text_into_chunks(**provision)
    ]


def chunk_heading(chunk):
    """Return the source of a chunk, such as "GDPR Article 5 (Principles ...)"."""
    if chunk["title"]:
        return f"{chunk['source_reference']} ({chunk['title']})"
    return chunk["source_reference"]


def embedding_input(chunk):
    """Return the text to embed, which includes the heading.

    Without it, a passage from the middle of an Article would not say what it is about.
    """
    return f"{chunk_heading(chunk)}\n{chunk['text']}"


def generate_embeddings(client, chunks):
    """Generate an embedding vector for each chunk, in batches."""
    vectors = []

    for start in range(0, len(chunks), EMBEDDING_BATCH_SIZE):
        batch = chunks[start : start + EMBEDDING_BATCH_SIZE]
        texts = [embedding_input(chunk) for chunk in batch]

        response = client.embeddings.create(
            model=EMBEDDING_MODEL,
            input=texts,
        )

        vectors.extend(item.embedding for item in response.data)

    return vectors


def index_fingerprint(chunks):
    """Identify the embedding model and the exact chunks an index was built from.

    Hashing the embedded texts themselves means that a new document, new chunk settings
    or a change to the chunking code all produce a different fingerprint.
    """
    payload = json.dumps([EMBEDDING_MODEL, [embedding_input(c) for c in chunks]])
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


def index_path(regulation):
    return INDEX_DIR / regulation.language / f"{regulation.key}.npz"


def load_or_build_index(client, regulation):
    """Return a regulation's index, calling the embeddings API only if no saved one fits."""
    chunks = create_document_chunks(regulation)
    if not chunks:
        raise ValueError(f"No text chunks could be created for {regulation.label}.")

    path = index_path(regulation)
    fingerprint = index_fingerprint(chunks)
    embeddings = load_saved_embeddings(path, fingerprint, len(chunks))
    reused = embeddings is not None

    if not reused:
        embeddings = np.array(generate_embeddings(client, chunks), dtype=np.float32)
        try:
            save_embeddings(path, fingerprint, embeddings)
        except OSError as error:
            # The app still works without a saved index; the next start pays again.
            logger.warning("Could not save the index to %s: %s", path, error)

    return {
        "provisions": referenced_provisions(regulation),
        "document_chunks": chunks,
        "document_embeddings": embeddings,
        "reused": reused,
    }
