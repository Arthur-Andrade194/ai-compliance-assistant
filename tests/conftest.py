from types import SimpleNamespace

import pytest

import dora_index


class FakeOpenAI:
    """Stands in for the OpenAI client and records what it was asked to embed."""

    def __init__(self, answer=""):
        self.answer = answer
        self.embedded_texts = []
        self.embeddings = SimpleNamespace(create=self._embed)
        self.responses = SimpleNamespace(create=self._respond)

    def _embed(self, model, input):
        self.embedded_texts.extend(input)
        vectors = [[float(len(text)), float(text.count("e")), 1.0] for text in input]
        return SimpleNamespace(
            data=[SimpleNamespace(embedding=vector) for vector in vectors]
        )

    def _respond(self, **kwargs):
        return SimpleNamespace(output_text=self.answer, status="completed")


@pytest.fixture(autouse=True)
def no_real_api_key(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)


@pytest.fixture
def index_path(tmp_path, monkeypatch):
    path = tmp_path / "index" / "dora.npz"
    monkeypatch.setattr(dora_index, "INDEX_PATH", path)
    return path


@pytest.fixture(scope="session")
def dora_chunks():
    return dora_index.create_document_chunks(
        dora_index.read_pdf_pages(dora_index.PDF_PATH)
    )
