"""Check that questions in everyday words find the Articles that answer them.

Run it with a real OPENAI_API_KEY after changing the search, the prompts or the model:

    python check_search.py

It searches all four regulations for each question and lists the expected provisions
that were not found. It does not generate answers. It costs well under a cent, plus the
embeddings of the regulations if there is no saved index yet.
"""

import os
import sys

from openai import OpenAI

from regulations import BY_KEY
from retrieval import DEFAULT_MODEL, find_passages
from search_index import load_or_build_index

# Each question with the provisions it must find: regulation, kind and number.
QUESTIONS = {
    "en": [
        ("My excel sheet has been leaked", [("gdpr", "Article", "33"), ("gdpr", "Article", "34")]),
        ("A customer wants me to delete everything I have on them", [("gdpr", "Article", "17")]),
        ("Can I keep emailing people who bought from us years ago?", [("gdpr", "Article", "6"), ("gdpr", "Article", "21")]),
        ("Our bank's systems went down for a whole day, who do we have to tell?", [("dora", "Article", "19")]),
        ("We're an insurer moving to the cloud, what goes in the contract?", [("dora", "Article", "30")]),
        ("We run a hospital and got hit by ransomware", [("nis2", "Article", "23")]),
        ("Can the boss get in trouble if our cybersecurity is bad?", [("nis2", "Article", "20")]),
        ("We use AI to screen CVs, is that ok?", [("ai_act", "Article", "26"), ("ai_act", "Annex", "III")]),
        ("Do I have to tell people they're chatting with a bot?", [("ai_act", "Article", "50")]),
        ("Can my boss use AI to read our emotions at work?", [("ai_act", "Article", "5")]),
    ],
    "es": [
        ("Se ha filtrado mi excel", [("gdpr", "Article", "33"), ("gdpr", "Article", "34")]),
        ("Un cliente quiere que borre todo lo que tengo sobre él", [("gdpr", "Article", "17")]),
        ("¿Puedo seguir mandando correos a gente que nos compró hace años?", [("gdpr", "Article", "6"), ("gdpr", "Article", "21")]),
        ("Los sistemas de nuestro banco se cayeron un día entero, ¿a quién avisamos?", [("dora", "Article", "19")]),
        ("Somos una aseguradora y nos pasamos a la nube, ¿qué ponemos en el contrato?", [("dora", "Article", "30")]),
        ("Llevamos un hospital y nos ha entrado un ransomware", [("nis2", "Article", "23")]),
        ("¿Se la puede cargar el jefe si nuestra ciberseguridad es mala?", [("nis2", "Article", "20")]),
        ("Usamos IA para filtrar currículums, ¿pasa algo?", [("ai_act", "Article", "26"), ("ai_act", "Annex", "III")]),
        ("¿Tengo que decirle a la gente que habla con un bot?", [("ai_act", "Article", "50")]),
        ("¿Puede mi jefe usar IA para leernos las emociones en el trabajo?", [("ai_act", "Article", "5")]),
    ],
}


def main():
    client = OpenAI()
    model = os.getenv("OPENAI_MODEL", DEFAULT_MODEL)
    failures = 0
    for language, questions in QUESTIONS.items():
        regulations = BY_KEY[language]
        indexes = [load_or_build_index(client, r) for r in regulations.values()]
        for question, expected in questions:
            passages = find_passages(
                client, model, question, history=[], indexes=indexes
            )
            found = {passage["source_reference"] for passage in passages}
            missing = [
                reference
                for key, kind, number in expected
                if (reference := regulations[key].reference(kind, number)) not in found
            ]
            failures += bool(missing)
            result = f"MISSING {', '.join(missing)}" if missing else "ok"
            print(f"[{language}] {question}: {result}")

    total = sum(map(len, QUESTIONS.values()))
    print(f"{total - failures} of {total} questions found every expected provision.")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
