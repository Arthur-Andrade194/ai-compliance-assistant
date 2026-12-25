"""The stored official texts are complete, current and clean."""

import json
import re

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


def text_of(key, kind, number):
    [provision] = [
        item
        for item in load_provisions(BY_KEY[key])
        if (item["kind"], item["number"]) == (kind, number)
    ]
    return provision["text"]


@pytest.mark.parametrize("key", list(BY_KEY))
def test_every_provision_is_present_once(key):
    articles, recitals, added_articles, annexes = EXPECTED[key]
    expected = (
        [("Recital", str(number)) for number in range(1, recitals + 1)]
        + [("Article", str(number)) for number in range(1, articles + 1)]
        + [("Article", number) for number in added_articles]
        + [("Annex", number) for number in annexes]
    )
    found = [(item["kind"], item["number"]) for item in load_provisions(BY_KEY[key])]
    assert sorted(found) == sorted(expected)


@pytest.mark.parametrize("key", list(BY_KEY))
def test_text_has_no_editorial_marks(key):
    for item in load_provisions(BY_KEY[key]):
        assert len(item["text"]) >= 30
        assert item["kind"] != "Article" or item["title"]
        assert not re.search(r"[►▼◄\0<>]|—{3}|\( ?\)", item["text"])


@pytest.mark.parametrize("regulation", REGULATIONS, ids=lambda item: item.key)
def test_stored_text_is_the_version_that_is_shown(regulation):
    document = json.loads(regulation.document_path.read_text(encoding="utf-8"))
    assert [source["celex"] for source in document["sources"]] == [
        regulation.recitals_celex,
        regulation.articles_celex,
    ]


def test_ai_act_includes_the_2026_amendment():
    dates = text_of("ai_act", "Article", "113")
    assert "2 December 2027" in dates and "2 August 2028" in dates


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
