"""The regulations the assistant knows, and where their official text comes from.

The texts in documents/*.json are created by fetch_regulations.py. This module does
not import Streamlit, so the build script and the tests can use it.
"""

import json
from dataclasses import dataclass
from pathlib import Path


DOCUMENTS_DIR = Path(__file__).resolve().parent / "documents"
EUR_LEX = "https://eur-lex.europa.eu/eli"


@dataclass(frozen=True)
class Regulation:
    key: str  # file name of the text and of the saved index
    label: str  # short name, used in citations
    name: str
    topic: str
    # CELEX numbers of the two official documents the text is taken from. Consolidated
    # versions leave the Recitals out, so those come from the Official Journal text.
    articles_celex: str
    recitals_celex: str
    articles_url: str
    recitals_url: str
    version: str
    amendments: str
    example_question: str
    note: str = ""  # context the model and the reader need to use the text correctly

    @property
    def document_path(self):
        return DOCUMENTS_DIR / f"{self.key}.json"


# Amendment status checked on EUR-Lex on 25 December 2026.
REGULATIONS = (
    Regulation(
        key="dora",
        label="DORA",
        name="Regulation (EU) 2022/2554",
        topic="Digital resilience of banks, insurers and other financial firms",
        articles_celex="32022R2554",
        recitals_celex="32022R2554",
        articles_url=f"{EUR_LEX}/reg/2022/2554/oj/eng",
        recitals_url=f"{EUR_LEX}/reg/2022/2554/oj/eng",
        version="Official Journal text of 27 December 2022",
        amendments="Not amended.",
        example_question="What must a DORA contract with an ICT provider contain?",
    ),
    Regulation(
        key="gdpr",
        label="GDPR",
        name="Regulation (EU) 2016/679",
        topic="Protection of personal data",
        articles_celex="02016R0679-20160504",
        recitals_celex="32016R0679",
        articles_url=f"{EUR_LEX}/reg/2016/679/2016-05-04/eng",
        recitals_url=f"{EUR_LEX}/reg/2016/679/oj/eng",
        version="Consolidated text of 4 May 2016",
        amendments="Not amended. Includes the official correction of 23 May 2018.",
        example_question="When do I need a data protection impact assessment?",
    ),
    Regulation(
        key="nis2",
        label="NIS2",
        name="Directive (EU) 2022/2555",
        topic="Cybersecurity of essential and important organisations",
        articles_celex="02022L2555-20221227",
        recitals_celex="32022L2555",
        articles_url=f"{EUR_LEX}/dir/2022/2555/2022-12-27/eng",
        recitals_url=f"{EUR_LEX}/dir/2022/2555/oj/eng",
        version="Consolidated text of 27 December 2022",
        amendments="Not amended. Includes the official correction of 22 December 2023.",
        example_question="Which organisations count as essential entities under NIS2?",
        note=(
            "NIS2 is a directive: it applies through each Member State's national law, "
            "which can add to it or differ in detail."
        ),
    ),
    Regulation(
        key="ai_act",
        label="AI Act",
        name="Regulation (EU) 2024/1689",
        topic="Rules for AI systems, based on their risk",
        articles_celex="02024R1689-20260727",
        recitals_celex="32024R1689",
        articles_url=f"{EUR_LEX}/reg/2024/1689/2026-07-27/eng",
        recitals_url=f"{EUR_LEX}/reg/2024/1689/oj/eng",
        version="Consolidated text of 27 July 2026",
        amendments=(
            "Amended by Regulation (EU) 2026/1744 (the Digital Omnibus on AI), "
            "and those changes are included."
        ),
        example_question="Which uses of AI are prohibited by the AI Act?",
        note=(
            "The AI Act's Articles and Annexes include the changes made by Regulation "
            "(EU) 2026/1744. Its Recitals are the original ones from 2024, so where a "
            "Recital and an Article disagree, the Article is the current rule. Under "
            "Article 113, most of the Act applies from 2 August 2026, but the high-risk "
            "rules in Chapter III, Sections 1 to 3, apply from 2 December 2027 (systems "
            "listed in Annex III) or 2 August 2028 (products covered by Annex I)."
        ),
    ),
)
BY_KEY = {regulation.key: regulation for regulation in REGULATIONS}
BY_LABEL = {regulation.label: regulation for regulation in REGULATIONS}


def load_provisions(regulation):
    """Return the Recitals, Articles and Annexes of a regulation.

    Each one is a dict with its kind, number, title and text.
    """
    document = json.loads(regulation.document_path.read_text(encoding="utf-8"))
    return document["provisions"]
