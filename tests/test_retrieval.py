"""How the legal texts for a question are found. OpenAI is faked, so no cost."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from check_search import QUESTIONS
from regulations import BY_KEY, REGULATIONS
from retrieval import (
    DEFAULT_MODEL,
    MAX_PICKED_PROVISIONS,
    MAX_PROVISION_CHARS,
    find_passages,
    list_provisions,
)
from search_index import create_document_chunks, referenced_provisions


class FakeOpenAI:
    """Picks the provisions it is given, and embeds every query as the same vector."""

    def __init__(self, provisions=(), search_text="In legal terms.", output=None):
        output = output or json.dumps(
            {"provisions": list(provisions), "search_text": search_text}
        )
        # The last output is repeated.
        self.outputs = output if isinstance(output, list) else [output]
        self.requests = []
        self.queries = []
        self.responses = SimpleNamespace(create=self._respond)
        self.embeddings = SimpleNamespace(create=self._embed)

    def _respond(self, **kwargs):
        self.requests.append(kwargs)
        output = self.outputs[min(len(self.requests), len(self.outputs)) - 1]
        if isinstance(output, Exception):
            raise output
        return SimpleNamespace(output_text=output, status="completed")

    def _embed(self, model, input):
        self.queries.append(input)
        return SimpleNamespace(data=[SimpleNamespace(embedding=[1.0, 0.0]) for _ in input])


def build_index(regulation):
    chunks = create_document_chunks(regulation)
    # The Recitals look most similar to any question, and the last chunk of each most.
    angles = [
        (0.1 if chunk["kind"] == "Recital" else 1.0) - position / 10000
        for position, chunk in enumerate(chunks)
    ]
    return {
        "provisions": referenced_provisions(regulation),
        "document_chunks": chunks,
        "document_embeddings": np.array(
            [[np.cos(angle), np.sin(angle)] for angle in angles], dtype=np.float32
        ),
    }


@pytest.fixture(scope="module")
def indexes():
    return {
        language: [build_index(regulation) for regulation in regulations]
        for language, regulations in REGULATIONS.items()
    }


def find(client, indexes, question="My excel sheet has been leaked", history=()):
    return find_passages(client, DEFAULT_MODEL, question, list(history), indexes)


def references(passages):
    return [passage["source_reference"] for passage in passages]


@pytest.mark.parametrize(
    "language, picked",
    [
        ("en", ["GDPR Article 33", "GDPR Article 34"]),
        ("es", ["RGPD artículo 33", "RGPD artículo 34"]),
    ],
)
def test_picked_articles_come_first_and_in_full(indexes, language, picked):
    client = FakeOpenAI(picked)
    passages = find(client, indexes[language])

    provisions = list_provisions(indexes[language])
    assert passages[:2] == [provisions[reference] for reference in picked]
    assert not set(picked) & set(references(passages[2:]))
    # The search uses the legal wording as well as the visitor's own.
    assert client.queries == [["In legal terms.", "My excel sheet has been leaked"]]


def test_model_chooses_from_all_articles_and_annexes_of_the_selection(indexes):
    client = FakeOpenAI()
    find(client, indexes["en"][:2])
    contents = client.requests[0]["instructions"]
    assert (
        "\nGDPR Article 33: Notification of a personal data breach to the supervisory "
        "authority\n" in contents
    )
    assert "\nDORA Article 64: " in contents
    assert "AI Act" not in contents and "Recital" not in contents
    schema = client.requests[0]["text"]["format"]["schema"]
    allowed = schema["properties"]["provisions"]["items"]["enum"]
    assert allowed == list(list_provisions(indexes["en"][:2]))


def test_allowed_references_fit_the_limits_of_openai(indexes):
    # At most 1,000 values, and 15,000 characters together if there are more than 250.
    for language in indexes.values():
        allowed = list_provisions(language)
        assert len(allowed) <= 1000
        assert sum(map(len, allowed)) <= 15000


@pytest.mark.parametrize(
    "first", [RuntimeError("down"), '{"provisions": [], "search_text": "First try."}']
)
def test_choosing_is_tried_again_if_it_finds_nothing(indexes, first):
    second = '{"provisions": ["AI Act Article 50"], "search_text": "Second try."}'
    client = FakeOpenAI(output=[first, second])
    passages = find(client, indexes["en"], "Must I say it's a bot?")
    assert passages[0]["source_reference"] == "AI Act Article 50"
    assert client.queries == [["Second try.", "Must I say it's a bot?"]]


def test_invented_repeated_and_excess_references_are_dropped(indexes):
    many = [f"GDPR Article {number}" for number in range(40, 60)]
    client = FakeOpenAI(["GDPR Article 400", "GDPR Recital 85", many[0], *many])
    passages = find(client, indexes["en"])
    assert references(passages)[:MAX_PICKED_PROVISIONS] == many[:MAX_PICKED_PROVISIONS]
    assert not set(many[MAX_PICKED_PROVISIONS:]) & set(references(passages))
    assert "GDPR Article 400" not in references(passages)


@pytest.mark.parametrize(
    "output", [RuntimeError("down"), "not JSON", '{"provisions": [', "[]", '{"provisions": []}']
)
def test_search_works_alone_when_choosing_fails(indexes, output):
    history = [
        {"role": "user", "content": "What is a breach?"},
        {"role": "assistant", "content": "An answer."},
    ]
    client = FakeOpenAI(output=output)
    passages = find(client, indexes["en"], "And who do I tell?", history)
    assert client.queries == [
        ["What is a breach?\nAnd who do I tell?", "And who do I tell?"]
    ]
    assert len(passages) == 12
    assert len(client.requests) == 2


def test_recitals_cannot_take_the_places_of_articles(indexes):
    several = find(FakeOpenAI(), indexes["en"])
    assert [p["kind"] == "Recital" for p in several] == [False, False, True] * 4
    single = find(FakeOpenAI(), indexes["en"][:1])
    assert [p["kind"] == "Recital" for p in single] == [False, False, False, True]


def test_long_provision_is_given_in_parts(indexes):
    passages = find(FakeOpenAI(["AI Act Article 3"]), indexes["en"])
    parts = [p for p in passages if p["source_reference"] == "AI Act Article 3"]
    assert 1 < len(parts)
    assert sum(len(part["text"]) for part in parts) <= MAX_PROVISION_CHARS
    chunks = [
        chunk for chunk in indexes["en"][3]["document_chunks"]
        if chunk["source_reference"] == "AI Act Article 3"
    ]
    positions = [chunks.index(part) for part in parts]
    assert positions == sorted(positions)


def test_only_definitions_are_too_long_to_give_in_full(indexes):
    assert {
        reference
        for language in indexes.values()
        for reference, provision in list_provisions(language).items()
        if len(provision["text"]) > MAX_PROVISION_CHARS
    } == {"AI Act Article 3", "DORA artículo 3", "Reglamento de IA artículo 3"}


def test_checked_questions_name_provisions_that_exist():
    for language, questions in QUESTIONS.items():
        for _, expected in questions:
            for key, kind, number in expected:
                assert any(
                    (p["kind"], p["source_reference"]) ==
                    (kind, BY_KEY[language][key].reference(kind, number))
                    for p in referenced_provisions(BY_KEY[language][key])
                )
