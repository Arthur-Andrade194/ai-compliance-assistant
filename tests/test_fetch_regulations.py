"""Extracting text from the two page layouts that the Publications Office uses."""

from fetch_regulations import extract_provisions


def extract(body, kind="Article"):
    return extract_provisions(f"<html><body>{body}</body></html>".encode(), {kind})


def test_official_journal_layout():
    assert extract(
        '<div id="art_2"><p class="oj-ti-art">Article 2</p>'
        '<div id="art_2.tit_1"><p class="oj-sti-art">Scope</p></div>'
        '<p>1.   This applies to<a href="#ntr1-L"> (<span class="oj-super">1</span>)</a>:</p>'
        "<table><tr><td><p>(a)</p></td><td><p>banks;</p></td></tr></table></div>"
    ) == [
        {
            "kind": "Article",
            "number": "2",
            "title": "Scope",
            "text": "1. This applies to:\n(a) banks;",
        }
    ]


def test_consolidated_layout_without_marks_of_changes():
    [article] = extract(
        '<div id="art_4a"><p class="title-article-norm">Article 4a</p>'
        '<p class="stitle-article-norm">Bias</p><p class="modref"><a>▼M1</a></p>'
        '<div class="norm"><span class="no-parag">1.  </span>'
        '<div class="norm inline-element">►C1 Providers ◄ may:'
        '<div class="grid-container"><div class="grid-list-column-1"><span>(a) </span></div>'
        '<div class="grid-list-column-2"><p>process data;</p></div></div></div></div>'
        "<p>▼M1 —————</p></div>"
    )
    assert article["number"] == "4a"
    assert article["text"] == "1. Providers may:\n(a) process data;"


def test_table_repeats_cells_that_span_rows():
    [annex] = extract(
        '<div id="anx_I"><p class="title-annex-1">ANNEX I</p><table border="1">'
        '<tr><td rowspan="2">Energy</td><td>Oil</td></tr><tr><td>Gas</td></tr>'
        "</table></div>",
        "Annex",
    )
    assert annex["text"] == "Energy | Oil\nEnergy | Gas"
