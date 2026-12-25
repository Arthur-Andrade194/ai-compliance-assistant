from dora_index import create_document_chunks, split_text_into_chunks


def split(text, **kwargs):
    return split_text_into_chunks(text, 3, "Article 1", "article", **kwargs)


def references(pages):
    return [
        (chunk["source_reference"], chunk["page"])
        for chunk in create_document_chunks(pages)
    ]


def test_short_text_is_one_chunk_with_its_source():
    assert split("  Some text.  ") == [
        {
            "text": "Some text.",
            "page": 3,
            "source_reference": "Article 1",
            "source_type": "article",
        }
    ]


def test_long_text_is_split_with_overlap():
    chunks = split("abcdefghij", chunk_size=4, overlap=1)
    assert [chunk["text"] for chunk in chunks] == ["abcd", "defg", "ghij"]


def test_blank_text_and_blank_pages_make_no_chunks():
    assert split("   \n ") == []
    assert create_document_chunks(["", "  \n"]) == []


def test_text_before_any_heading_is_unidentified():
    [chunk] = create_document_chunks(["Preamble text"])
    assert chunk["source_type"] == "unidentified"
    assert chunk["source_reference"] == "Unidentified section"


def test_article_headings_split_a_page():
    page = "Article 1\nSubject matter\nArticle 2a\nScope"
    assert references([page]) == [("Article 1", 1), ("Article 2a", 1)]


def test_article_carries_over_to_the_next_page():
    pages = ["Article 5\nGovernance", "", "continued text"]
    assert references(pages) == [("Article 5", 1), ("Article 5", 3)]


def test_article_mentioned_in_a_sentence_is_not_a_heading():
    page = "Article 5\nas referred to in\nArticle 6 of this Regulation"
    assert references([page]) == [("Article 5", 1)]


def test_recital_number_on_its_own_line_is_detected():
    page = "(1)\nFirst recital\n(2)\nSecond recital"
    chunks = create_document_chunks([page])
    assert [chunk["source_reference"] for chunk in chunks] == ["Recital 1", "Recital 2"]
    assert {chunk["source_type"] for chunk in chunks} == {"recital"}


def test_recital_text_on_the_same_line_as_its_number_is_detected():
    pages = ["Whereas:\n(1) First recital\n(2) Second recital"]
    assert references(pages) == [
        ("Unidentified section", 1),
        ("Recital 1", 1),
        ("Recital 2", 1),
    ]


def test_footnotes_are_not_recitals():
    pages = ["(1) First recital\n(1) OJ C 343, 26.8.2021", "(2) Second recital"]
    assert references(pages) == [
        ("Recital 1", 1),
        ("Unidentified section", 1),
        ("Recital 2", 2),
    ]


def test_numbered_points_inside_an_article_are_not_recitals():
    page = "(1)\nLast recital\nArticle 3\nDefinitions\n(1)\nfirst definition"
    assert references([page]) == [("Recital 1", 1), ("Article 3", 1)]


def test_every_article_in_the_dora_pdf_is_detected(dora_chunks):
    found = {c["source_reference"] for c in dora_chunks if c["source_type"] == "article"}
    assert found == {f"Article {number}" for number in range(1, 65)}


def test_every_recital_in_the_dora_pdf_is_detected(dora_chunks):
    found = {c["source_reference"] for c in dora_chunks if c["source_type"] == "recital"}
    assert found == {f"Recital {number}" for number in range(1, 107)}
