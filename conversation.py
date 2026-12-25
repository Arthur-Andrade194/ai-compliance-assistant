"""Select the chat history that is sent with a follow-up question."""

# Limits on the chat history sent with each question, to control cost.
MAX_HISTORY_EXCHANGES = 3
MAX_HISTORY_QUESTION_CHARS = 500
MAX_HISTORY_ANSWER_CHARS = 1500


def shorten(text, max_chars):
    """Cut text to at most max_chars characters, marking the cut."""
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 1].rstrip() + "…"


def recent_history(messages):
    """Return the latest answered exchanges, shortened, as model input messages.

    Questions that never got an answer (because of an error) are skipped.
    """
    exchanges = [
        (question, answer)
        for question, answer in zip(messages, messages[1:])
        if question["role"] == "user" and answer["role"] == "assistant"
    ]

    history = []
    for question, answer in exchanges[-MAX_HISTORY_EXCHANGES:]:
        history.append(
            {
                "role": "user",
                "content": shorten(question["content"], MAX_HISTORY_QUESTION_CHARS),
            }
        )
        history.append(
            {
                "role": "assistant",
                "content": shorten(answer["content"], MAX_HISTORY_ANSWER_CHARS),
            }
        )
    return history
