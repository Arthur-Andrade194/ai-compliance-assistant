from itertools import chain

import numpy as np
import pytest

import build_index
import search_index
from conftest import FakeOpenAI
from regulations import BY_KEY, REGULATIONS

LAW = BY_KEY["en"]["gdpr"]


@pytest.fixture
def provisions(monkeypatch, index_dir):
    """Use a law of two Articles, and return them so a test can change them."""
    provisions = [
        {"kind": "Article", "number": "1", "title": "Subject matter", "text": "Rules."},
        {"kind": "Article", "number": "2", "title": "Scope", "text": "Who is covered."},
    ]
    monkeypatch.setattr(search_index, "load_provisions", lambda regulation: provisions)
    return provisions


def start(regulation=LAW):
    """Start with a new client, and return the index and the number of texts embedded."""
    client = FakeOpenAI()
    index = search_index.load_or_build_index(client, regulation)
    return index, len(client.embedded_texts)


def test_second_start_reuses_the_saved_index(provisions):
    first, first_embedded = start()
    second, second_embedded = start()

    assert (first_embedded, second_embedded) == (2, 0)
    assert (first["reused"], second["reused"]) == (False, True)
    assert second["document_chunks"] == first["document_chunks"]
    np.testing.assert_array_equal(
        second["document_embeddings"], first["document_embeddings"]
    )


def test_changed_document_rebuilds_the_index(provisions):
    start()
    provisions[1]["text"] = "A different scope."
    assert start()[1] == 2
    assert start()[1] == 0


def test_changed_title_rebuilds_the_index(provisions):
    start()
    provisions[1]["title"] = "Territorial scope"
    assert start()[1] == 2


def test_each_regulation_has_its_own_index(provisions):
    start(BY_KEY["en"]["gdpr"])
    assert start(BY_KEY["en"]["nis2"])[1] == 2
    assert start(BY_KEY["en"]["gdpr"])[1] == 0


def test_each_language_has_its_own_index(provisions):
    start(BY_KEY["en"]["dora"])
    assert start(BY_KEY["es"]["dora"])[1] == 2
    assert start(BY_KEY["en"]["dora"])[1] == 0


def test_changed_chunking_rebuilds_the_index(provisions, monkeypatch):
    start()
    original = search_index.split_text_into_chunks
    monkeypatch.setattr(
        search_index,
        "split_text_into_chunks",
        lambda **provision: original(**provision, chunk_size=5, overlap=1),
    )
    assert start()[1] > 2


def test_changed_embedding_model_rebuilds_the_index(provisions, monkeypatch):
    start()
    monkeypatch.setattr(search_index, "EMBEDDING_MODEL", "another-model")
    assert start()[1] == 2


@pytest.mark.parametrize("damage", [b"", b"not an index", None])
def test_damaged_index_is_rebuilt(provisions, damage):
    start()
    index_path = search_index.index_path(LAW)
    content = index_path.read_bytes()
    index_path.write_bytes(content[: len(content) // 2] if damage is None else damage)
    assert start()[1] == 2
    assert start()[1] == 0


def test_app_still_starts_when_the_index_cannot_be_saved(provisions, index_dir):
    index_dir.write_text("a file where the folder should be")
    index, embedded = start()
    assert embedded == 2
    assert len(index["document_embeddings"]) == 2


def test_build_script_saves_the_index_for_the_first_start(provisions, monkeypatch, capsys):
    monkeypatch.setattr(build_index, "OpenAI", lambda api_key: FakeOpenAI())
    build_index.main()
    output = capsys.readouterr().out
    for regulation in chain.from_iterable(REGULATIONS.values()):
        assert f"Built the {regulation.label} index ({regulation.language}): 2 chunks" in output
        assert start(regulation)[1] == 0


def test_build_script_fails_when_the_index_is_not_saved(provisions, index_dir, monkeypatch):
    monkeypatch.setattr(build_index, "OpenAI", lambda api_key: FakeOpenAI())
    index_dir.write_text("a file where the folder should be")
    with pytest.raises(SystemExit):
        build_index.main()
