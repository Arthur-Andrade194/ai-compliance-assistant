"""Turn the citations in an answer into links."""

import re


EUR_LEX_URL = "https://eur-lex.europa.eu/eli/reg/2022/2554/oj/eng"
# EUR-Lex anchor prefix and highest number for each kind of reference in DORA.
EUR_LEX_ANCHORS = {"Article": ("art", 64), "Recital": ("rct", 106)}
LEGAL_CITATION = re.compile(
    r"\[(?P<label>(?P<kind>Article|Recital)\s+(?P<number>\d+)"
    r"(?:\s*\([0-9A-Za-z]+\))*"  # paragraph and points, such as (1)(a)
    r",\s*PDF pages?\s+\d+(?:\s*[-–]\s*\d+)?)\]"
    r"(?!\()"  # already a link
)


def link_legal_references(answer):
    """Link Article/Recital citations to that provision in the official EUR-Lex text.

    Paragraph references link to their Article. References to provisions that DORA
    does not contain are left as plain text.
    """

    def add_link(match):
        anchor, highest_number = EUR_LEX_ANCHORS[match["kind"]]
        number = int(match["number"])
        if not 1 <= number <= highest_number:
            return match[0]
        return f"[{match['label']}]({EUR_LEX_URL}#{anchor}_{number})"

    return LEGAL_CITATION.sub(add_link, answer)
