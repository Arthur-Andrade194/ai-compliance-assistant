from regulations import BY_KEY
from search_index import chunk_heading, embedding_input, split_text_into_chunks


def split(text, **kwargs):
    return split_text_into_chunks(text, "GDPR Article 1", "Subject matter", "Article", **kwargs)


def test_short_text_is_one_chunk_with_its_source():
    assert split("  Some text.  ") == [
        {
            "text": "Some text.",
            "source_reference": "GDPR Article 1",
            "title": "Subject matter",
            "kind": "Article",
        }
    ]


def test_long_text_is_split_with_overlap():
    chunks = split("abcdefghij", chunk_size=4, overlap=1)
    assert [chunk["text"] for chunk in chunks] == ["abcd", "defg", "ghij"]


def test_blank_text_makes_no_chunks():
    assert split("   \n ") == []


def test_every_chunk_is_embedded_with_its_heading():
    chunks = split("abcdefghij", chunk_size=4, overlap=1)
    assert [embedding_input(chunk) for chunk in chunks] == [
        "GDPR Article 1 (Subject matter)\nabcd",
        "GDPR Article 1 (Subject matter)\ndefg",
        "GDPR Article 1 (Subject matter)\nghij",
    ]


def test_heading_without_a_title():
    chunk = {"source_reference": "GDPR Recital 1", "title": "", "text": "Text"}
    assert chunk_heading(chunk) == "GDPR Recital 1"


def test_chunks_name_their_regulation(all_chunks):
    for language, regulations in all_chunks.items():
        for key, chunks in regulations.items():
            label = BY_KEY[language][key].label
            assert chunks
            assert all(chunk["source_reference"].startswith(f"{label} ") for chunk in chunks)
