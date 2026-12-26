"""Download the official texts and save them as documents/<language>/*.json.

The app does not run this. Run it by hand after changing a version in regulations.py:

    pip install -r requirements-dev.txt
    python fetch_regulations.py

The source is the Publications Office of the European Union, which also supplies the
texts on EUR-Lex.
"""

import hashlib
import json
import re
import urllib.request
from itertools import chain

from lxml import html

from regulations import REGULATIONS


SOURCE_URL = "http://publications.europa.eu/resource/celex/{celex}"
ELEMENT_ID = re.compile(r"(?P<kind>art|rct|anx)_(?P<number>[0-9]+[a-z]*|[IVXLC]+)")
KINDS = {"art": "Article", "rct": "Recital", "anx": "Annex"}
BLOCK_TAGS = {"p", "div", "table", "tbody", "tr", "td", "hr", "br"}
HEADING_CLASSES = ("title-article-norm", "oj-ti-art", "title-annex-1", "oj-doc-ti")
TITLE_CLASSES = ("stitle-article-norm", "oj-sti-art", "title-annex-2")
# Marks in consolidated texts that show which act a passage comes from, and footnotes.
SKIPPED_CLASSES = ("modref", "arrow", "footnote", "oj-note")

HTTP_LANGUAGES = {"en": "eng", "es": "spa"}

# Official corrections that change a Recital, because consolidated texts have no Recitals.
# The corrections to Articles and Annexes are part of the consolidated text. Sources:
# English GDPR: OJ L 127, 23.5.2018, p. 2.
# Spanish GDPR: OJ L 127, 23.5.2018, p. 3, and OJ L 74, 4.3.2021, p. 35.
# Spanish AI Act: OJ L, 2025/90802, 9.10.2025.
RECITAL_CORRECTIONS = {
    ("en", "gdpr", "71"): (
        (
            "interests and rights of the data subject and that prevents, inter alia,",
            "interests and rights of the data subject, and prevent, inter alia,",
        ),
        (
            "or that result in measures having such an effect",
            "or processing that results in measures having such an effect",
        ),
    ),
    ("es", "gdpr", "23"): (
        (
            "interesados que residen en la Unión por un responsable",
            "interesados que se encuentran en la Unión por un responsable",
        ),
        (
            "interesados que residan en la Unión, debe",
            "interesados que se encuentran en la Unión, debe",
        ),
    ),
    ("es", "gdpr", "24"): (
        (
            "interesados que residen en la Unión por un responsable",
            "interesados que se encuentran en la Unión por un responsable",
        ),
    ),
    ("es", "gdpr", "71"): (
        (
            "cualquier forma de tratamiento de los datos personales",
            "cualquier forma de tratamiento automatizado de los datos personales",
        ),
        (
            "del interesado y se impidan, entre otras cosas,",
            "del interesado e impedir, entre otras cosas,",
        ),
        (
            "o que den lugar a medidas que produzcan tal efecto",
            "o tratamiento que dé lugar a medidas que produzcan tal efecto",
        ),
    ),
    ("es", "gdpr", "80"): (
        (
            "interesados que residan en la Unión y cuyas",
            "interesados que se encuentran en la Unión y cuyas",
        ),
    ),
    ("es", "ai_act", "134"): (
        ("(ultrasuplantaciones)", "(ultrafalsificaciones)"),
        ("con las ultrasuplantaciones", "con las ultrafalsificaciones"),
    ),
}


def download(celex, language):
    request = urllib.request.Request(
        SOURCE_URL.format(celex=celex),
        headers={
            "Accept": "application/xhtml+xml",
            "Accept-Language": HTTP_LANGUAGES[language],
        },
    )
    with urllib.request.urlopen(request, timeout=120) as response:
        return response.read()


def has_class(element, names):
    return any(name in names for name in (element.get("class") or "").split())


def table_rows(table):
    """Return the text of each row, repeating cells that span several rows.

    Each row then makes sense by itself, such as "Energy | Electricity | Producers".
    """
    rows = []
    spanning = {}  # column: (rows left, text)
    # Not the rows of a table inside a cell, which only lays out a list.
    for row in table.xpath("./tr | ./thead/tr | ./tbody/tr"):
        cells = iter(row.findall("td"))
        texts = []
        while True:
            column = len(texts)
            rows_left, text = spanning.get(column, (0, ""))
            if rows_left:
                spanning[column] = (rows_left - 1, text)
            else:
                cell = next(cells, None)
                if cell is None:
                    break
                text = " ".join(plain_text(cell).split())
                spanning[column] = (int(cell.get("rowspan", 1)) - 1, text)
            texts.append(text)
        if not re.match(r"\(\^\d+\)", texts[0]):  # footnotes under the table
            rows.append(" | ".join(text for text in texts if text))
    return "\n".join(rows)


def raw_text(element):
    """Return the text of an element, with a line break around each block."""
    if not isinstance(element.tag, str) or has_class(element, SKIPPED_CLASSES):
        return ""
    if element.tag == "a" and re.match(r"#(E|ntr)", element.get("href") or ""):
        return ""  # footnote reference
    if element.tag == "table" and (
        element.get("border") == "1" or has_class(element, ("oj-table",))
    ):
        return f"\n{table_rows(element)}\n"

    parts = [collapse(element.text)]
    for child in element:
        parts.append(raw_text(child))
        parts.append(collapse(child.tail))
    text = "".join(parts)

    if has_class(element, ("superscript", "oj-super")):
        return f"^{text.strip()}"  # 10^25, not 1025
    # A list marker such as (a), or a paragraph number, stays on the line of its text.
    is_marker = has_class(element, ("grid-list-column-1", "no-parag")) or (
        element.tag == "td" and element.getnext() is not None
    )
    if is_marker:
        return f"\n{text.strip()}\0"
    return f"\n{text}\n" if element.tag in BLOCK_TAGS else text


def collapse(text):
    return re.sub(r"\s+", " ", text or "")


def plain_text(element):
    text = re.sub(r"\0\s*", " ", raw_text(element))
    text = re.sub(r"\(\s*\)", "", text)  # brackets of a removed footnote reference
    text = re.sub(r"[►▼][A-Z]\d*|◄", "", text)  # start and end marks of a change
    text = text.replace("—————", "")  # shown where a passage was deleted
    lines = (re.sub(r"\s+", " ", line).strip() for line in text.splitlines())
    return re.sub(r" ([,;.)])", r"\1", "\n".join(line for line in lines if line))


def extract_provisions(content, kinds):
    """Return the provisions of the given kinds in an official XHTML document."""
    root = html.fromstring(content, parser=html.HTMLParser(encoding="utf-8"))
    provisions = []
    for element in root.iter("div"):
        match = ELEMENT_ID.fullmatch(element.get("id") or "")
        if not match or KINDS[match["kind"]] not in kinds:
            continue
        titles = []
        for child in list(element.iter()):
            heading = " ".join(plain_text(child).split())
            # One Annex has its title in a second element of the heading class.
            if has_class(child, TITLE_CLASSES) or (
                has_class(child, HEADING_CLASSES)
                and not re.match(r"(Article|Artículo|ANNEX|ANEXO)\s", heading)
            ):
                titles.append(heading)
            if has_class(child, HEADING_CLASSES + TITLE_CLASSES):
                child.drop_tree()
        provisions.append(
            {
                "kind": KINDS[match["kind"]],
                "number": match["number"],
                "title": " ".join(titles),
                "text": plain_text(element),
            }
        )
    return provisions


def correct_recitals(regulation, recitals):
    for recital in recitals:
        place = (regulation.language, regulation.key, recital["number"])
        for old, new in RECITAL_CORRECTIONS.get(place, ()):
            if old not in recital["text"]:
                raise ValueError(f"{place}: {old!r} not found")
            recital["text"] = recital["text"].replace(old, new)


def fetch(regulation):
    sources = []
    provisions = []
    for celex, kinds in (
        (regulation.recitals_celex, {"Recital"}),
        (regulation.articles_celex, {"Article", "Annex"}),
    ):
        content = download(celex, regulation.language)
        sources.append(
            {
                "provides": sorted(kinds),
                "celex": celex,
                "url": SOURCE_URL.format(celex=celex),
                "sha256": hashlib.sha256(content).hexdigest(),
            }
        )
        provisions.extend(extract_provisions(content, kinds))

    correct_recitals(
        regulation, [item for item in provisions if item["kind"] == "Recital"]
    )
    return {
        "regulation": f"{regulation.name} ({regulation.label})",
        "sources": sources,
        "provisions": provisions,
    }


def main():
    for regulation in chain.from_iterable(REGULATIONS.values()):
        document = fetch(regulation)
        regulation.document_path.write_text(
            json.dumps(document, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
        )
        print(f"{regulation.label} ({regulation.language}): {len(document['provisions'])} provisions")


if __name__ == "__main__":
    main()
