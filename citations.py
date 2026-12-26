"""Turn the citations in an answer into links, in every language of the app."""

import re
from functools import lru_cache

from regulations import (
    BY_KEY,
    KIND_NAMES,
    REGULATIONS,
    SPANISH_SUFFIXES,
    load_provisions,
)


ANCHORS = {"Article": "art", "Recital": "rct", "Annex": "anx"}
LAW_KEYS = {
    regulation.label: regulation.key
    for regulations in REGULATIONS.values()
    for regulation in regulations
}
# The word for the kind of provision tells which language a citation is in.
KINDS = {
    name.lower(): (language, kind)
    for language, names in KIND_NAMES.items()
    for kind, name in names.items()
}
SUFFIX_LETTERS = {suffix: letter for letter, suffix in SPANISH_SUFFIXES.items()}


def one_of(words):
    return "|".join(re.escape(word) for word in words)


# What connects several parts of a provision, as in "(1), (4)" or "apartados 1, 2 y 4".
JOIN = r"(?:\s*[,–-]\s*(?:(?:and|or|y|e|o)\s+)?|\s+(?:and|or|to|y|e|o|a)\s+)"

CITATION = (
    rf"(?P<law>{one_of(LAW_KEYS)}),?\s+"
    rf"(?P<kind>(?i:{one_of(KINDS)}))\s+"
    rf"(?P<number>\d+(?:\s+(?:{one_of(SUFFIX_LETTERS)})|[a-z]*)|[IVXLC]+)\b"
    # paragraphs and points, such as (1)(a), (1)–(2) or (1), (4)
    rf"(?:(?:{JOIN}|\s*)\([0-9A-Za-z]+\))*"
    # parts written out, such as ", point 5(b)", ", Section A" or ", apartado 1, letra a)"
    r"(?:,?\s+(?:points?|paragraphs?|[Ss]ection|apartados?|párrafos?|letras?|puntos?"
    r"|incisos?|[Ss]ección)\s+\(?[0-9A-Za-z]+\)?(?:\([0-9A-Za-z]+\))*"
    rf"(?:{JOIN}\(?(?:\d+|[a-z])\)?(?![0-9A-Za-z]))*)*"
)
ONE_CITATION = re.compile(CITATION)
UNNAMED = re.sub(r"\?P<\w+>", "", CITATION)
# One or more citations in square brackets that are not already a link.
CITATION_GROUP = re.compile(
    rf"\[(?P<citations>{UNNAMED}(?:\s*[;,]\s*{UNNAMED})*)\](?!\()"
)


@lru_cache(maxsize=None)
def known_provisions(regulation):
    return frozenset(
        (provision["kind"], provision["number"])
        for provision in load_provisions(regulation)
    )


def provision_url(regulation, kind, number):
    """Return the EUR-Lex link to a provision, or None if the law does not contain it."""
    if (kind, number) not in known_provisions(regulation):
        return None
    is_recital = kind == "Recital"
    page = regulation.recitals_url if is_recital else regulation.articles_url
    return f"{page}#{ANCHORS[kind]}_{number}"


def citation_url(match):
    """Return the EUR-Lex link to a matched citation, in the citation's language."""
    language, kind = KINDS[match["kind"].lower()]
    digits, *suffix = match["number"].split()
    number = digits + SUFFIX_LETTERS[suffix[0]] if suffix else digits
    return provision_url(BY_KEY[language][LAW_KEYS[match["law"]]], kind, number)


def reference_url(source_reference):
    """Return the EUR-Lex link to a reference such as "GDPR Article 33"."""
    return citation_url(ONE_CITATION.fullmatch(source_reference))


def link_legal_references(answer):
    """Link citations such as [GDPR Article 33(1)] to that provision on EUR-Lex.

    Paragraph references link to their Article. References to provisions that the law
    does not contain are left as plain text.
    """

    def link_group(group):
        linked = []
        for match in ONE_CITATION.finditer(group["citations"]):
            url = citation_url(match)
            linked.append(f"[{match[0]}]({url})" if url else f"[{match[0]}]")
        return " ".join(linked)

    return CITATION_GROUP.sub(link_group, answer)
