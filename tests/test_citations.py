import pytest

from citations import link_legal_references, reference_url
from regulations import BY_KEY, REGULATIONS, load_provisions

LINK_STARTS = {
    "dora": "https://eur-lex.europa.eu/eli/reg/2022/2554/oj/eng",
    "gdpr": "https://eur-lex.europa.eu/eli/reg/2016/679/2016-05-04/eng",
    "nis2": "https://eur-lex.europa.eu/eli/dir/2022/2555/2022-12-27/eng",
    "ai_act": "https://eur-lex.europa.eu/eli/reg/2024/1689/2026-07-27/eng",
}


@pytest.mark.parametrize(
    "citation, key, anchor",
    [
        ("DORA Article 6", "dora", "art_6"),
        ("GDPR Article 33(1)", "gdpr", "art_33"),
        ("GDPR, Article 33 (1)(a)", "gdpr", "art_33"),
        ("NIS2 Article 23(4), point (a)", "nis2", "art_23"),
        ("NIS2 Annex I", "nis2", "anx_I"),
        ("AI Act Article 4a", "ai_act", "art_4a"),
        ("AI Act Annex III, point 5(b)", "ai_act", "anx_III"),
    ],
)
def test_citation_links_to_the_cited_provision(citation, key, anchor):
    assert link_legal_references(f"See [{citation}].") == (
        f"See [{citation}]({LINK_STARTS[key]}#{anchor})."
    )


def test_recitals_link_to_the_official_journal():
    # The consolidated texts that the Articles link to contain no Recitals.
    assert link_legal_references("[AI Act Recital 12]") == (
        "[AI Act Recital 12](https://eur-lex.europa.eu/eli/reg/2024/1689/oj/eng#rct_12)"
    )


@pytest.mark.parametrize(
    "citation",
    ["DORA Article 65", "GDPR Article 2a", "GDPR Annex I", "NIS2 Recital 145"],
)
def test_provision_that_the_law_does_not_contain_is_not_linked(citation):
    assert link_legal_references(f"[{citation}]") == f"[{citation}]"


@pytest.mark.parametrize("separator", ["; ", ", "])
def test_citations_sharing_brackets_are_linked_separately(separator):
    group = f"[GDPR Article 33(1){separator}NIS2 Article 23]"
    assert link_legal_references(group) == (
        f"[GDPR Article 33(1)]({LINK_STARTS['gdpr']}#art_33) "
        f"[NIS2 Article 23]({LINK_STARTS['nis2']}#art_23)"
    )


@pytest.mark.parametrize(
    "text",
    ["GDPR Article 33", "[Article 33]", "[GDPR]", "No citation.",
     f"[GDPR Article 33]({LINK_STARTS['gdpr']}#art_33)"],
)
def test_other_text_is_left_alone(text):
    assert link_legal_references(text) == text


def test_every_provision_has_a_link():
    for regulation in REGULATIONS:
        for item in load_provisions(regulation):
            assert reference_url(f"{regulation.label} {item['kind']} {item['number']}")
