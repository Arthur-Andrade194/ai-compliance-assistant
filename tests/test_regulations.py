"""The stored official texts are complete, current and clean."""

import json
import re
from itertools import chain

import pytest

from regulations import BY_KEY, REGULATIONS, load_provisions


# Highest Article and Recital number, extra Articles added by amendments, and Annexes.
EXPECTED = {
    "dora": (64, 106, [], []),
    "gdpr": (99, 173, [], []),
    "nis2": (46, 144, [], ["I", "II", "III"]),
    "ai_act": (
        113,
        180,
        ["4a", "60a", "75a", "75b", "75c", "75d"],
        "I II III IV V VI VII VIII IX X XI XII XIII XIV".split(),
    ),
}


ALL_REGULATIONS = list(chain.from_iterable(REGULATIONS.values()))
each_regulation = pytest.mark.parametrize(
    "regulation", ALL_REGULATIONS, ids=lambda item: f"{item.language}-{item.key}"
)


def text_of(key, kind, number, language="en"):
    [provision] = [
        item
        for item in load_provisions(BY_KEY[language][key])
        if (item["kind"], item["number"]) == (kind, number)
    ]
    return provision["text"]


@each_regulation
def test_every_provision_is_present_once(regulation):
    articles, recitals, added_articles, annexes = EXPECTED[regulation.key]
    expected = (
        [("Recital", str(number)) for number in range(1, recitals + 1)]
        + [("Article", str(number)) for number in range(1, articles + 1)]
        + [("Article", number) for number in added_articles]
        + [("Annex", number) for number in annexes]
    )
    found = [(item["kind"], item["number"]) for item in load_provisions(regulation)]
    assert sorted(found) == sorted(expected)


@each_regulation
def test_text_has_no_editorial_marks(regulation):
    for item in load_provisions(regulation):
        assert len(item["text"]) >= 30
        assert item["kind"] != "Article" or item["title"]
        assert not re.search(r"[►▼◄\0<>]|—{3}|\( ?\)", item["text"])


@each_regulation
def test_stored_text_is_the_version_that_is_shown(regulation):
    document = json.loads(regulation.document_path.read_text(encoding="utf-8"))
    assert [source["celex"] for source in document["sources"]] == [
        regulation.recitals_celex,
        regulation.articles_celex,
    ]


def test_ai_act_includes_the_2026_amendment():
    dates = text_of("ai_act", "Article", "113")
    assert "2 December 2027" in dates and "2 August 2028" in dates
    # The note that the model gets repeats the dates, so they must match the Article.
    for language, article in (("en", dates), ("es", text_of("ai_act", "Article", "113", "es"))):
        note = BY_KEY[language]["ai_act"].note
        found = re.findall(r"\d+ (?:de )?[A-Za-z]+ (?:de )?20\d\d", note)
        assert len(found) == 6
        assert all(date in article for date in found)


def test_corrections_are_included():
    # Without the corrections: "criteria", "on 17 January 2025", "and that prevents".
    assert "draft requirements for accreditation" in text_of("gdpr", "Article", "41")
    assert "shall, by 17 January 2025" in text_of("nis2", "Article", "19")
    assert "and prevent, inter alia" in text_of("gdpr", "Recital", "71")


def test_list_and_table_layout():
    assert "\n(a) credit institutions;" in text_of("dora", "Article", "2")
    assert "\n1. Energy | (c) Oil | — Operators of oil transmission pipelines" in text_of(
        "nis2", "Annex", "I"
    )
    assert "10^25" in text_of("ai_act", "Article", "51")


def test_both_languages_have_the_same_provisions():
    for key, english in BY_KEY["en"].items():
        for item, spanish_item in zip(
            load_provisions(english), load_provisions(BY_KEY["es"][key]), strict=True
        ):
            assert (item["kind"], item["number"]) == (
                spanish_item["kind"],
                spanish_item["number"],
            )
            assert bool(item["title"]) == bool(spanish_item["title"])
            # A passage lost in one language would make the lengths differ more.
            assert 0.8 < len(spanish_item["text"]) / len(item["text"]) < 1.6


def test_spanish_texts_include_their_own_corrections():
    def spanish(key, kind, number):
        return text_of(key, kind, number, "es")

    assert "interesados que se encuentren en la Unión" in spanish("gdpr", "Article", "3")
    assert "sin dilación indebida" in spanish("gdpr", "Article", "12")
    for number in ("23", "24", "80"):
        assert "que se encuentran en la Unión" in spanish("gdpr", "Recital", number)
    assert "tratamiento automatizado de los datos" in spanish("gdpr", "Recital", "71")
    assert "ultrafalsificación" in spanish("ai_act", "Article", "3")
    assert "ultrasuplantaciones" not in spanish("ai_act", "Recital", "134")
    assert "2 de diciembre de 2027" in spanish("ai_act", "Article", "113")


def test_spanish_table_layout():
    assert "\n1. Energía | c) Crudo | — Operadores de oleoductos" in text_of(
        "nis2", "Annex", "I", "es"
    )


def test_added_articles_use_the_numbering_of_each_language():
    assert BY_KEY["en"]["ai_act"].reference("Article", "75b") == "AI Act Article 75b"
    assert BY_KEY["es"]["ai_act"].reference("Article", "75b") == (
        "Reglamento de IA artículo 75 ter"
    )
