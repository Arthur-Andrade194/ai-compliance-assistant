"""Turn the citations in an answer into links."""

import re
from functools import lru_cache

from regulations import BY_LABEL, REGULATIONS, load_provisions


ANCHORS = {"Article": "art", "Recital": "rct", "Annex": "anx"}
CITATION = (
    r"(?P<law>" + "|".join(re.escape(law.label) for law in REGULATIONS) + r"),?\s+"
    r"(?P<kind>Article|Recital|Annex)\s+"
    r"(?P<number>\d+[a-z]*|[IVXLC]+)\b"
    r"(?:\s*\([0-9A-Za-z]+\))*"  # paragraph and points, such as (1)(a)
    # a point written out, such as ", point 5(b)" or ", Section A"
    r"(?:,?\s+(?:points?|paragraphs?|[Ss]ection)\s+\(?[0-9A-Za-z]+\)?(?:\([0-9A-Za-z]+\))*)?"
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


def reference_url(source_reference):
    """Return the EUR-Lex link to a reference such as "GDPR Article 33"."""
    match = ONE_CITATION.fullmatch(source_reference)
    return provision_url(BY_LABEL[match["law"]], match["kind"], match["number"])


def link_legal_references(answer):
    """Link citations such as [GDPR Article 33(1)] to that provision on EUR-Lex.

    Paragraph references link to their Article. References to provisions that the law
    does not contain are left as plain text.
    """

    def link_group(group):
        linked = []
        for match in ONE_CITATION.finditer(group["citations"]):
            url = provision_url(BY_LABEL[match["law"]], match["kind"], match["number"])
            linked.append(f"[{match[0]}]({url})" if url else f"[{match[0]}]")
        return " ".join(linked)

    return CITATION_GROUP.sub(link_group, answer)
