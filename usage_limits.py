"""Usage limits that keep the public app from running up the OpenAI bill.

Counters live in memory. The daily counter is shared by all visitors of one
running app instance and goes back to zero when that instance restarts.
"""

import logging
import os
import threading
from dataclasses import dataclass
from datetime import datetime, timezone

logger = logging.getLogger(__name__)


def read_int_setting(name, default, minimum=0):
    """Read a whole number from the environment, using the default if it is invalid."""
    raw_value = os.getenv(name, "").strip()
    if not raw_value:
        return default

    try:
        value = int(raw_value)
    except ValueError:
        value = None

    if value is None or value < minimum:
        logger.warning(
            "%s must be a whole number of at least %d. Using the default, %d.",
            name,
            minimum,
            default,
        )
        return default

    return value


@dataclass(frozen=True)
class UsageLimits:
    questions_per_session: int
    questions_per_day: int
    question_chars: int
    output_tokens: int

    @classmethod
    def from_environment(cls):
        return cls(
            questions_per_session=read_int_setting("MAX_QUESTIONS_PER_SESSION", 10),
            questions_per_day=read_int_setting("MAX_QUESTIONS_PER_DAY", 100),
            question_chars=read_int_setting("MAX_QUESTION_CHARS", 500, minimum=1),
            # 16 is the smallest value the OpenAI Responses API accepts.
            output_tokens=read_int_setting("MAX_OUTPUT_TOKENS", 4000, minimum=16),
        )


class DailyCounter:
    """Thread-safe count of the questions accepted since midnight UTC."""

    def __init__(self):
        self._lock = threading.Lock()
        self._day = None
        self._count = 0

    def try_acquire(self, limit):
        """Count one question and return True, or return False if the limit is reached."""
        with self._lock:
            today = datetime.now(timezone.utc).date()
            if today != self._day:
                self._day = today
                self._count = 0

            if self._count >= limit:
                return False

            self._count += 1
            return True


# Streamlit reruns app.py on every interaction but imports this module once, so
# all visitors of the running instance share this counter.
daily_counter = DailyCounter()


def check_question(question, session_count, limits, counter=daily_counter):
    """Return why a question is refused, or None if it is accepted.

    An accepted question is counted towards the daily limit straight away, before
    OpenAI is called, so failed or interrupted answers count too.
    """
    if len(question) > limits.question_chars:
        return (
            f"Your question is {len(question):,} characters long. "
            f"The maximum is {limits.question_chars:,}. Please shorten it and try again."
        )

    if session_count >= limits.questions_per_session:
        return (
            "You have reached the limit of "
            f"{limits.questions_per_session:,} questions for this session."
        )

    if not counter.try_acquire(limits.questions_per_day):
        return (
            "The assistant has reached its daily question limit for all visitors. "
            "Please come back after midnight UTC."
        )

    return None
