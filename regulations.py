"""The regulations the assistant knows, and where their official text comes from.

Each language has its own entries, because the official editions differ in more than
their words: they have their own corrections, and not every consolidated version exists
in every language. The texts in documents/<language>/*.json are created by fetch_regulations.py. This module does
not import Streamlit, so the build script and the tests can use it.
"""

import json
from dataclasses import dataclass
from pathlib import Path


DOCUMENTS_DIR = Path(__file__).resolve().parent / "documents"
EUR_LEX = "https://eur-lex.europa.eu/eli"

# How each language names the kinds of provision in a citation.
KIND_NAMES = {
    "en": {"Article": "Article", "Recital": "Recital", "Annex": "Annex"},
    "es": {"Article": "artículo", "Recital": "considerando", "Annex": "anexo"},
}
# Articles added by an amendment are numbered "4a" in English and "4 bis" in Spanish.
SPANISH_SUFFIXES = {"a": "bis", "b": "ter", "c": "quater", "d": "quinquies"}


@dataclass(frozen=True)
class Regulation:
    language: str
    key: str  # file name of the text and of the saved index, the same in all languages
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
        return DOCUMENTS_DIR / self.language / f"{self.key}.json"

    def reference(self, kind, number):
        """Return the citation of a provision, such as "GDPR Article 33".

        The number is the one in the stored text, which is the English form.
        """
        if self.language == "es" and number[-1] in SPANISH_SUFFIXES:
            number = f"{number[:-1]} {SPANISH_SUFFIXES[number[-1]]}"
        return f"{self.label} {KIND_NAMES[self.language][kind]} {number}"


# Amendment status checked on EUR-Lex on 25 December 2026.
ENGLISH = (
    Regulation(
        language="en",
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
        language="en",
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
        language="en",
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
        language="en",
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
            "Article 113, most of the Act applies from 2 August 2026. The prohibited "
            "practices in Article 5 already applied from 2 February 2025, except points "
            "(ba) and (bb) and paragraphs 1a and 1b, which apply from 2 December 2026. "
            "The rules on general-purpose AI models apply from 2 August 2025. The high-risk "
            "rules in Chapter III, Sections 1 to 3, apply from 2 December 2027 (systems "
            "listed in Annex III) or 2 August 2028 (products covered by Annex I)."
        ),
    ),
)

# The Spanish editions were corrected separately from the English ones. NIS2 has no
# consolidated text in Spanish, and its corrections do not concern the Spanish edition.
SPANISH = (
    Regulation(
        language="es",
        key="dora",
        label="DORA",
        name="Reglamento (UE) 2022/2554",
        topic="Resiliencia digital de bancos, aseguradoras y otras entidades financieras",
        articles_celex="32022R2554",
        recitals_celex="32022R2554",
        articles_url=f"{EUR_LEX}/reg/2022/2554/oj/spa",
        recitals_url=f"{EUR_LEX}/reg/2022/2554/oj/spa",
        version="Texto del Diario Oficial de 27 de diciembre de 2022",
        amendments="Sin modificaciones.",
        example_question=(
            "¿Qué debe incluir un contrato con un proveedor de TIC según DORA?"
        ),
    ),
    Regulation(
        language="es",
        key="gdpr",
        label="RGPD",
        name="Reglamento (UE) 2016/679",
        topic="Protección de datos personales",
        articles_celex="02016R0679-20160504",
        recitals_celex="32016R0679",
        articles_url=f"{EUR_LEX}/reg/2016/679/2016-05-04/spa",
        recitals_url=f"{EUR_LEX}/reg/2016/679/oj/spa",
        version="Texto consolidado de 4 de mayo de 2016",
        amendments=(
            "Sin modificaciones. Incluye las correcciones oficiales de 23 de mayo de "
            "2018 y 4 de marzo de 2021."
        ),
        example_question=(
            "¿Cuándo necesito una evaluación de impacto relativa a la protección de datos?"
        ),
    ),
    Regulation(
        language="es",
        key="nis2",
        label="NIS2",
        name="Directiva (UE) 2022/2555",
        topic="Ciberseguridad de las entidades esenciales e importantes",
        articles_celex="32022L2555",
        recitals_celex="32022L2555",
        articles_url=f"{EUR_LEX}/dir/2022/2555/oj/spa",
        recitals_url=f"{EUR_LEX}/dir/2022/2555/oj/spa",
        version="Texto del Diario Oficial de 27 de diciembre de 2022",
        amendments="Sin modificaciones.",
        example_question="¿Qué organizaciones son entidades esenciales según NIS2?",
        note=(
            "NIS2 (en español, también SRI 2) es una directiva: se aplica a través de la "
            "legislación nacional de cada Estado miembro, que puede ampliarla o diferir "
            "en los detalles."
        ),
    ),
    Regulation(
        language="es",
        key="ai_act",
        label="Reglamento de IA",
        name="Reglamento (UE) 2024/1689",
        topic="Normas para los sistemas de IA en función de su riesgo",
        articles_celex="02024R1689-20260727",
        recitals_celex="32024R1689",
        articles_url=f"{EUR_LEX}/reg/2024/1689/2026-07-27/spa",
        recitals_url=f"{EUR_LEX}/reg/2024/1689/oj/spa",
        version="Texto consolidado de 27 de julio de 2026",
        amendments=(
            "Modificado por el Reglamento (UE) 2026/1744 (ómnibus digital sobre IA), con "
            "los cambios incluidos. Incluye las correcciones oficiales de 9 de octubre de "
            "2025 y 4 de mayo de 2026."
        ),
        example_question="¿Qué usos de la IA prohíbe el Reglamento de IA?",
        note=(
            "Los artículos y anexos del Reglamento de IA incluyen los cambios del "
            "Reglamento (UE) 2026/1744. Los considerandos son los originales de 2024, así "
            "que, si un considerando y un artículo no coinciden, la norma vigente es el "
            "artículo. Según el artículo 113, la mayor parte del Reglamento se aplica desde "
            "el 2 de agosto de 2026. Las prácticas prohibidas del artículo 5 ya se aplicaban "
            "desde el 2 de febrero de 2025, salvo las letras b bis) y b ter) y los "
            "apartados 1 bis y 1 ter, aplicables desde el 2 de diciembre de 2026. Las normas "
            "sobre modelos de IA de uso general se aplican desde el 2 de agosto de 2025. Las "
            "normas sobre alto riesgo del capítulo III, "
            "secciones 1 a 3, se aplican desde el 2 de diciembre de 2027 (sistemas "
            "enumerados en el anexo III) o el 2 de agosto de 2028 (productos regulados por "
            "el anexo I)."
        ),
    ),
)

REGULATIONS = {"en": ENGLISH, "es": SPANISH}
BY_KEY = {
    language: {regulation.key: regulation for regulation in regulations}
    for language, regulations in REGULATIONS.items()
}


def load_provisions(regulation):
    """Return the Recitals, Articles and Annexes of a regulation.

    Each one is a dict with its kind, number, title and text.
    """
    document = json.loads(regulation.document_path.read_text(encoding="utf-8"))
    return document["provisions"]
