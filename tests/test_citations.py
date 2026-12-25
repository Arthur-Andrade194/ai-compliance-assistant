import pytest

from citations import EUR_LEX_ANCHORS, EUR_LEX_URL, link_legal_references


@pytest.mark.parametrize(
    "citation, anchor",
    [
        ("Article 6, PDF page 30", "art_6"),
        ("Article 6(1), PDF page 30", "art_6"),
        ("Article 28(1)(a), PDF page 50", "art_28"),
        ("Article 64, PDF pages 78-79", "art_64"),
        ("Recital 47, PDF page 11", "rct_47"),
    ],
)
def test_citation_links_to_the_cited_provision(citation, anchor):
    assert link_legal_references(f"See [{citation}].") == (
        f"See [{citation}]({EUR_LEX_URL}#{anchor})."
    )


@pytest.mark.parametrize(
    "citation",
    ["Article 65, PDF page 30", "Article 2a, PDF page 5", "Recital 107, PDF page 11"],
)
def test_provision_that_dora_does_not_contain_is_not_linked(citation):
    assert link_legal_references(f"[{citation}]") == f"[{citation}]"


def test_linked_range_matches_the_indexed_regulation(dora_chunks):
    references = {chunk["source_reference"] for chunk in dora_chunks}
    for kind, (_, highest_number) in EUR_LEX_ANCHORS.items():
        found = {int(r.split()[1]) for r in references if r.startswith(kind)}
        assert found == set(range(1, highest_number + 1))


def test_every_citation_in_an_answer_is_linked():
    answer = "[Article 6, PDF page 30] and [Recital 47, PDF page 11]"
    assert link_legal_references(answer).count("](https://eur-lex.europa.eu/") == 2


@pytest.mark.parametrize(
    "text", ["[PDF page 30]", "Article 6, PDF page 30", "[Article 6]", "No citation.",
             f"[Article 6, PDF page 30]({EUR_LEX_URL}#art_6)"]
)
def test_other_text_is_left_alone(text):
    assert link_legal_references(text) == text
