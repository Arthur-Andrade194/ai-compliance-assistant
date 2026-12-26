"""Tests for the usage limits. OpenAI is faked, so they never spend credit."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import openai
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

import usage_limits

APP = str(Path(__file__).resolve().parent.parent / "app.py")
SETTINGS = (
    "MAX_QUESTIONS_PER_SESSION",
    "MAX_QUESTIONS_PER_DAY",
    "MAX_QUESTION_CHARS",
    "MAX_OUTPUT_TOKENS",
)


@pytest.fixture
def fake_openai(monkeypatch, index_dir):
    """Replace the OpenAI client and record the calls made for questions."""
    fake = SimpleNamespace(searches=[], answers=[], status="completed", error=None)

    def embed(model, input):
        # A question is one text, or two for a follow-up. Index batches are larger.
        if len(input) <= 2:
            fake.searches.append(input[-1])
        return SimpleNamespace(data=[SimpleNamespace(embedding=[1.0, 0.5]) for _ in input])

    def respond(**kwargs):
        if "text" in kwargs:  # the search step, which is not the answer
            return SimpleNamespace(output_text="", status="completed")
        fake.answers.append(kwargs)
        if fake.error:
            raise fake.error
        return SimpleNamespace(output_text="Fake answer", status=fake.status)

    client = SimpleNamespace(
        embeddings=SimpleNamespace(create=embed),
        responses=SimpleNamespace(create=respond),
    )
    monkeypatch.setattr(openai, "OpenAI", lambda **kwargs: client)
    monkeypatch.setenv("OPENAI_API_KEY", "fake-key")
    for name in SETTINGS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(usage_limits.daily_counter, "_count", 0)
    st.cache_resource.clear()
    return fake


def open_app():
    app = AppTest.from_file(APP, default_timeout=60).run()
    assert not app.exception
    assert not app.error
    return app


def ask(app, question="What is DORA?"):
    app.chat_input[0].set_value(question).run()
    assert not app.exception
    return [warning.value for warning in app.warning]


def test_session_limit(fake_openai, monkeypatch):
    monkeypatch.setenv("MAX_QUESTIONS_PER_SESSION", "2")
    app = open_app()

    assert ask(app) == []
    assert ask(app) == []
    assert "limit of 2 questions for this session" in ask(app)[0]
    assert len(fake_openai.searches) == len(fake_openai.answers) == 2

    assert ask(open_app()) == []


def test_daily_limit_is_shared_by_sessions(fake_openai, monkeypatch):
    monkeypatch.setenv("MAX_QUESTIONS_PER_DAY", "2")

    assert ask(open_app()) == []
    assert ask(open_app()) == []
    assert "daily question limit" in ask(open_app())[0]
    assert len(fake_openai.searches) == len(fake_openai.answers) == 2


def test_question_length(fake_openai, monkeypatch):
    monkeypatch.setenv("MAX_QUESTION_CHARS", "20")
    monkeypatch.setenv("MAX_QUESTIONS_PER_DAY", "1")
    app = open_app()

    assert "21 characters long" in ask(app, "x" * 21)[0]
    assert fake_openai.searches == fake_openai.answers == []

    # The refused question was not counted, and the exact maximum is allowed.
    assert ask(app, "x" * 20) == []


def test_failed_answers_count(fake_openai, monkeypatch):
    monkeypatch.setenv("MAX_QUESTIONS_PER_DAY", "1")
    fake_openai.error = RuntimeError("OpenAI is down")
    app = open_app()

    ask(app)
    assert "OpenAI is down" in app.error[0].value
    assert "daily question limit" in ask(app)[0]
    assert len(fake_openai.answers) == 1


def test_answer_length_is_capped(fake_openai):
    fake_openai.status = "incomplete"
    app = open_app()
    ask(app)

    assert fake_openai.answers[0]["max_output_tokens"] == 4000
    assert "cut short" in app.session_state.messages[-1]["content"]


def test_daily_counter_resets_at_midnight_utc(monkeypatch):
    now = datetime(2026, 1, 1, 23, 59, tzinfo=timezone.utc)
    monkeypatch.setattr(
        usage_limits, "datetime", SimpleNamespace(now=lambda tz: now.astimezone(tz))
    )
    counter = usage_limits.DailyCounter()

    assert counter.try_acquire(1)
    assert not counter.try_acquire(1)
    now = datetime(2026, 1, 2, 0, 0, tzinfo=timezone.utc)
    assert counter.try_acquire(1)


def test_daily_counter_with_simultaneous_questions():
    counter = usage_limits.DailyCounter()
    with ThreadPoolExecutor(max_workers=20) as pool:
        accepted = list(pool.map(lambda _: counter.try_acquire(50), range(500)))
    assert sum(accepted) == 50


@pytest.mark.parametrize(
    "value, expected", [("", 10), ("abc", 10), ("-1", 10), ("0", 0), (" 25 ", 25)]
)
def test_settings(monkeypatch, value, expected):
    monkeypatch.setenv("MAX_QUESTIONS_PER_SESSION", value)
    assert usage_limits.UsageLimits.from_environment().questions_per_session == expected
