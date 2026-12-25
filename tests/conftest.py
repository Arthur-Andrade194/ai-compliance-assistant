from types import SimpleNamespace

import pytest

import search_index
from regulations import REGULATIONS


class FakeOpenAI:
    """Stands in for the OpenAI client and records what it was asked."""

    def __init__(self, answer=""):
        self.answer = answer
        self.embedded_texts = []
        self.requests = []
        self.embeddings = SimpleNamespace(create=self._embed)
        self.responses = SimpleNamespace(create=self._respond)

    def _embed(self, model, input):
        self.embedded_texts.extend(input)
        vectors = [[float(len(text)), float(text.count("e")), 1.0] for text in input]
        return SimpleNamespace(
            data=[SimpleNamespace(embedding=vector) for vector in vectors]
        )

    def _respond(self, **kwargs):
        self.requests.append(kwargs)
        return SimpleNamespace(output_text=self.answer, status="completed")


@pytest.fixture(autouse=True)
def no_real_api_key(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)


@pytest.fixture
def index_dir(tmp_path, monkeypatch):
    path = tmp_path / "index"
    monkeypatch.setattr(search_index, "INDEX_DIR", path)
    return path


@pytest.fixture(scope="session")
def all_chunks():
    """The chunks of each regulation, by its language and key."""
    return {
        language: {
            regulation.key: search_index.create_document_chunks(regulation)
            for regulation in regulations
        }
        for language, regulations in REGULATIONS.items()
    }
