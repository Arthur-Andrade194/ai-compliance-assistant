"""The Spanish version, and how the language is chosen. OpenAI is faked, so no cost."""

import re
import string

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

import search_index
import usage_limits
from conftest import FakeOpenAI
from regulations import BY_KEY
from translations import TEXTS, browser_language, translate

SPANISH_TITLE = TEXTS["es"]["headline"]
ENGLISH_TITLE = TEXTS["en"]["headline"]


@pytest.fixture
def client(index_dir, monkeypatch):
    st.cache_resource.clear()
    fake = FakeOpenAI(answer="Sí [RGPD artículo 33, apartado 1].")
    monkeypatch.setattr("openai.OpenAI", lambda api_key: fake)
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setattr(usage_limits.daily_counter, "_count", 0)
    yield fake
    st.cache_resource.clear()


def open_app(locale=None, language=None):
    app = AppTest.from_file(str(search_index.PROJECT_DIR / "app.py"), default_timeout=60)
    app.context["locale"] = locale
    if language:
        app.query_params["lang"] = language
    app.run()
    assert not app.exception and not app.error
    return app


def choose(app, language):
    app.segmented_control(key="language").set_value(language).run()
    assert not app.exception and not app.error


@pytest.mark.parametrize(
    "locale, language",
    [
        ("es", "es"),
        ("es-ES", "es"),
        ("es-419", "es"),
        ("ES_mx", "es"),
        ("en-GB", "en"),
        ("fr-FR", "en"),
        ("est", "en"),
        ("", "en"),
        (None, "en"),
    ],
)
def test_browser_language(locale, language):
    assert browser_language(locale) == language


def test_every_text_is_translated_with_the_same_values():
    def fields(template):
        return {field for _, field, _, _ in string.Formatter().parse(template) if field}

    assert TEXTS["en"].keys() == TEXTS["es"].keys()
    for name, english in TEXTS["en"].items():
        assert fields(english) == fields(TEXTS["es"][name]), name


def test_numbers_use_the_separator_of_the_language():
    assert "1,500" in translate("en", "ask", maximum=1500)
    assert "1.500" in translate("es", "ask", maximum=1500)


def test_spanish_browser_opens_the_spanish_version(client):
    app = open_app("es-ES")
    assert app.title[0].value == SPANISH_TITLE
    assert app.button[0].label == BY_KEY["es"]["dora"].example_question
    # Only the texts of the language in use are loaded.
    assert {path.name for path in search_index.INDEX_DIR.iterdir()} == {"es"}


def test_other_browsers_open_the_english_version(client):
    assert open_app("de-DE").title[0].value == ENGLISH_TITLE


def test_language_in_the_address_wins_over_the_browser(client):
    assert open_app("en-US", language="es").title[0].value == SPANISH_TITLE
    assert open_app("es-ES", language="en").title[0].value == ENGLISH_TITLE
    assert open_app("es-ES", language="xx").title[0].value == SPANISH_TITLE


def test_spanish_question_uses_the_spanish_texts(client):
    app = open_app("es-ES")
    app.chat_input[0].set_value("¿A quién hay que notificar?").run()
    assert not app.exception and not app.error

    request = client.requests[-1]
    prompt = request["input"][-1]["content"]
    labels = re.findall(r"\[Source \d+ \| (.+?) (?:artículo|considerando|anexo) ", prompt)
    assert labels == ["DORA"] * 3 + ["RGPD"] * 3 + ["NIS2"] * 3 + ["Reglamento de IA"] * 3
    assert "[RGPD artículo 33, apartado 1]" in request["instructions"]
    assert "respond in Spanish" in request["instructions"]
    assert "[GDPR" not in request["instructions"] + prompt
    assert (
        "Sí [RGPD artículo 33, apartado 1]"
        f"({BY_KEY['es']['gdpr'].articles_url}#art_33)."
    ) in [markdown.value for markdown in app.markdown]


def test_changing_the_language_keeps_the_chat_and_the_selection(client):
    app = open_app("es-ES")
    app.pills[0].set_value(["gdpr"]).run()
    app.chat_input[0].set_value("¿A quién hay que notificar?").run()
    spanish_answer = next(m.value for m in app.markdown if m.value.startswith("Sí"))

    choose(app, "en")
    assert app.query_params["lang"] == "en"
    assert app.pills[0].label == TEXTS["en"]["selector"]
    assert app.pills[0].value == ["gdpr"]
    assert app.session_state.question_count == 1
    # The earlier answer keeps its Spanish citation and link.
    assert spanish_answer in [markdown.value for markdown in app.markdown]
    assert "Searched: GDPR" in [caption.value for caption in app.caption]

    app.chat_input[0].set_value("And after that?").run()
    assert not app.exception and not app.error
    assert "[Source 1 | GDPR " in client.requests[-1]["input"][-1]["content"]


def test_limits_are_explained_in_spanish(client, monkeypatch):
    monkeypatch.setenv("MAX_QUESTIONS_PER_SESSION", "0")
    app = open_app("es-ES")
    app.chat_input[0].set_value("¿Qué es DORA?").run()
    assert app.warning[0].value == translate("es", "session_limit", maximum=0)
    assert client.requests == []
