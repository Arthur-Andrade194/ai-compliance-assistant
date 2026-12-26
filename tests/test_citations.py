import pytest

from citations import link_legal_references, reference_url
from regulations import REGULATIONS, load_provisions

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
        ("NIS2 Article 21(1)–(2), (4)", "nis2", "art_21"),
        ("DORA Article 30(2)(c) and (d)", "dora", "art_30"),
        ("GDPR Article 6, paragraphs 1 and 4", "gdpr", "art_6"),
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
    for language, regulations in REGULATIONS.items():
        page_language = {"en": "/eng#", "es": "/spa#"}[language]
        for regulation in regulations:
            for item in load_provisions(regulation):
                reference = regulation.reference(item["kind"], item["number"])
                url = reference_url(reference)
                assert page_language in url and url.endswith(f"_{item['number']}")


SPANISH_GDPR = "https://eur-lex.europa.eu/eli/reg/2016/679/2016-05-04/spa"
SPANISH_AI_ACT = "https://eur-lex.europa.eu/eli/reg/2024/1689/2026-07-27/spa"


@pytest.mark.parametrize(
    "citation, url",
    [
        ("RGPD artículo 33", f"{SPANISH_GDPR}#art_33"),
        ("RGPD, Artículo 33(1)", f"{SPANISH_GDPR}#art_33"),
        ("RGPD artículo 6, apartado 1, letra f)", f"{SPANISH_GDPR}#art_6"),
        ("RGPD artículo 33, apartados 1, 2, 4 y 5", f"{SPANISH_GDPR}#art_33"),
        ("RGPD artículo 6, apartado 1, letras a), b) y f)", f"{SPANISH_GDPR}#art_6"),
        ("Reglamento de IA artículo 4 bis, apartado 1", f"{SPANISH_AI_ACT}#art_4a"),
        ("Reglamento de IA artículo 75 quinquies", f"{SPANISH_AI_ACT}#art_75d"),
        ("Reglamento de IA anexo III, punto 5, letra b)", f"{SPANISH_AI_ACT}#anx_III"),
        (
            "NIS2 considerando 102",
            "https://eur-lex.europa.eu/eli/dir/2022/2555/oj/spa#rct_102",
        ),
        # The model may keep the name used in the question.
        ("GDPR artículo 33", f"{SPANISH_GDPR}#art_33"),
    ],
)
def test_spanish_citation_links_to_the_spanish_text(citation, url):
    assert link_legal_references(f"[{citation}]") == f"[{citation}]({url})"


def test_spanish_citations_sharing_brackets_are_linked_separately():
    group = "[RGPD artículo 33, apartado 1; RGPD artículo 34]"
    assert link_legal_references(group) == (
        f"[RGPD artículo 33, apartado 1]({SPANISH_GDPR}#art_33) "
        f"[RGPD artículo 34]({SPANISH_GDPR}#art_34)"
    )


def test_lists_of_parts_end_at_the_next_citation():
    group = "[RGPD artículo 33, apartados 1 y 2, RGPD artículo 34, apartado 1]"
    assert link_legal_references(group) == (
        f"[RGPD artículo 33, apartados 1 y 2]({SPANISH_GDPR}#art_33) "
        f"[RGPD artículo 34, apartado 1]({SPANISH_GDPR}#art_34)"
    )


def test_spanish_provision_that_does_not_exist_is_not_linked():
    citation = "[RGPD artículo 33 bis]"
    assert link_legal_references(citation) == citation
