"""The start screen and the files it needs. OpenAI is faked, so no cost."""

import re
import tomllib

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

import search_index
import usage_limits
from conftest import FakeOpenAI
from interface import LOGO, SAMPLES, STATIC_DIR, STYLESHEET, SYMBOL, sample_html
from regulations import BY_KEY, load_provisions
from translations import translate


@pytest.fixture
def app(index_dir, monkeypatch):
    st.cache_resource.clear()
    monkeypatch.setattr("openai.OpenAI", lambda api_key: FakeOpenAI(answer="Yes."))
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("MAX_QUESTIONS_PER_SESSION", "1")
    monkeypatch.setattr(usage_limits.daily_counter, "_count", 0)
    path = str(search_index.PROJECT_DIR / "app.py")
    yield AppTest.from_file(path, default_timeout=60).run()
    st.cache_resource.clear()


@pytest.mark.parametrize("language", ["en", "es"])
def test_sample_quotes_the_official_text(language):
    sample = SAMPLES[language]
    [article] = [
        item["text"]
        for item in load_provisions(BY_KEY[language]["gdpr"])
        if (item["kind"], item["number"]) == ("Article", "33")
    ]
    quote = sample["before"] + sample["marked"] + sample["after"]
    assert quote.strip("…") in article
    assert f'{BY_KEY[language]["gdpr"].articles_url}#art_33"' in sample_html(language)


def test_files_exist():
    config = tomllib.loads(
        (search_index.PROJECT_DIR / ".streamlit" / "config.toml").read_text()
    )
    assert config["server"]["enableStaticServing"]
    addresses = [font["url"] for font in config["theme"]["fontFaces"]]
    addresses += re.findall(r'src="\./(.+?)"', LOGO)
    assert len(addresses) == 3
    for address in addresses:
        assert (STATIC_DIR / address.removeprefix("app/static/")).is_file()
    assert STYLESHEET.is_file() and SYMBOL.is_file()


def test_start_screen_makes_room_for_the_chat(app):
    assert len(app.title) == 1
    app.button(key="example_gdpr").click().run()
    assert not app.exception and not app.error
    assert not app.title
    assert [button.label for button in app.button] == [translate("en", "new_chat")]


def test_new_chat_does_not_reset_the_limit(app):
    app.chat_input[0].set_value("What is DORA?").run()
    app.button[0].click().run()
    assert not app.exception and not app.error
    assert app.session_state.messages == [] and len(app.title) == 1

    app.chat_input[0].set_value("And NIS2?").run()
    assert app.warning[0].value == translate("en", "session_limit", maximum=1)
