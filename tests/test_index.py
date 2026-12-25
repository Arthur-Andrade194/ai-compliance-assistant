import numpy as np
import pytest

import build_index
import dora_index
from conftest import FakeOpenAI

PAGES = ["Article 1\nSubject matter", "Article 2\nScope"]


@pytest.fixture
def pages(monkeypatch, index_path):
    """Use a two-page document, and return its pages so a test can change them."""
    pages = list(PAGES)
    monkeypatch.setattr(dora_index, "read_pdf_pages", lambda path: pages)
    return pages


def start():
    """Start with a new client, and return the index and the number of texts embedded."""
    client = FakeOpenAI()
    index = dora_index.load_or_build_index(client)
    return index, len(client.embedded_texts)


def test_second_start_reuses_the_saved_index(pages):
    first, first_embedded = start()
    second, second_embedded = start()

    assert (first_embedded, second_embedded) == (2, 0)
    assert (first["reused"], second["reused"]) == (False, True)
    assert second["document_chunks"] == first["document_chunks"]
    np.testing.assert_array_equal(
        second["document_embeddings"], first["document_embeddings"]
    )


def test_changed_document_rebuilds_the_index(pages):
    start()
    pages[1] = "Article 2\nA different scope"
    assert start()[1] == 2
    assert start()[1] == 0


def test_changed_chunking_rebuilds_the_index(pages, monkeypatch):
    start()
    original = dora_index.split_text_into_chunks
    monkeypatch.setattr(
        dora_index,
        "split_text_into_chunks",
        lambda *args: original(*args, chunk_size=10, overlap=2),
    )
    assert start()[1] > 2


def test_changed_embedding_model_rebuilds_the_index(pages, monkeypatch):
    start()
    monkeypatch.setattr(dora_index, "EMBEDDING_MODEL", "another-model")
    assert start()[1] == 2


@pytest.mark.parametrize("damage", [b"", b"not an index", None])
def test_damaged_index_is_rebuilt(pages, index_path, damage):
    start()
    content = index_path.read_bytes()
    index_path.write_bytes(content[: len(content) // 2] if damage is None else damage)
    assert start()[1] == 2
    assert start()[1] == 0


def test_app_still_starts_when_the_index_cannot_be_saved(pages, index_path):
    index_path.parent.write_text("a file where the folder should be")
    index, embedded = start()
    assert embedded == 2
    assert len(index["document_embeddings"]) == 2


def test_build_script_saves_the_index_for_the_first_start(pages, monkeypatch, capsys):
    monkeypatch.setattr(build_index, "OpenAI", lambda api_key: FakeOpenAI())
    build_index.main()
    assert "Built the DORA index: 2 chunks" in capsys.readouterr().out
    assert start()[1] == 0


def test_build_script_fails_when_the_index_is_not_saved(pages, index_path, monkeypatch):
    monkeypatch.setattr(build_index, "OpenAI", lambda api_key: FakeOpenAI())
    index_path.parent.write_text("a file where the folder should be")
    with pytest.raises(SystemExit):
        build_index.main()
