import pytest

from citations import link_legal_references


@pytest.mark.parametrize(
    "citation", ["Article 6, PDF page 30", "Article 2a, PDF page 5", "Recital 47, PDF page 11"]
)
def test_identified_citation_links_to_eur_lex(citation):
    linked = link_legal_references(f"See [{citation}].")
    assert linked.startswith(f"See [{citation}](https://eur-lex.europa.eu/")
    assert linked.endswith(").")


def test_every_citation_in_an_answer_is_linked():
    answer = "[Article 6, PDF page 30] and [Recital 47, PDF page 11]"
    assert link_legal_references(answer).count("](https://eur-lex.europa.eu/") == 2


@pytest.mark.parametrize(
    "text", ["[PDF page 30]", "Article 6, PDF page 30", "[Article 6]", "No citation."]
)
def test_other_text_is_left_alone(text):
    assert link_legal_references(text) == text
