"""Turn the citations in an answer into links."""

import re


def link_legal_references(answer):
    """Turn identified Article/Recital citations into links to the official EUR-Lex text."""
    eur_lex_url = "https://eur-lex.europa.eu/eli/reg/2022/2554/oj/eng"

    return re.sub(
        r"\[((?:Article|Recital)\s+\d+[A-Za-z]?),\s*(PDF page\s+\d+)\]",
        lambda match: f"[{match.group(1)}, {match.group(2)}]({eur_lex_url})",
        answer,
    )
