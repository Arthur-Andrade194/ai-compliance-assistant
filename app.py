import os
from datetime import datetime, timezone
from functools import partial

import streamlit as st
from openai import OpenAI

from citations import link_legal_references, reference_url
from conversation import recent_history
from interface import LOGO, STYLESHEET, SYMBOL, example_html, footer_html, sample_html
from regulations import BY_KEY
from retrieval import DEFAULT_MODEL, find_passages
from search_index import chunk_heading, load_or_build_index
from translations import LANGUAGES, browser_language, translate
from usage_limits import UsageLimits, check_question


MODEL = os.getenv("OPENAI_MODEL", DEFAULT_MODEL)
API_KEY = os.getenv("OPENAI_API_KEY")
LIMITS = UsageLimits.from_environment()

SYSTEM_INSTRUCTIONS = """
You are an AI Compliance Assistant helping users understand regulatory documents.

Sources:
Use only the legal texts supplied with the question and the notes on the selected
regulations as your factual source. Do not fill gaps with assumptions or outside
knowledge.
The legal texts come only from the regulations the user selected, and are only the
parts that a search found. When they come from several regulations, say which
regulation each statement is about, and never present a rule of one regulation as a
rule of another. Leave out regulations whose texts are not relevant to the question.
Do not conclude that a regulation has no rule on a subject because none was supplied.
Use earlier messages in the conversation only to understand what the user is
asking. They are not a factual source: support and cite every legal claim from the
legal texts supplied with the current question, even if an earlier answer stated it.

Citations:
Cite every material legal claim using the exact source reference supplied with
the legal text. A citation always names the regulation and uses this exact format:
{citation_examples}.
When the legal text itself shows the paragraph or point number, you may add it to
the Article number, for example {paragraph_example}.
Keep this format, and the names used in the source references, whatever the
language of the answer.
Put each citation in its own square brackets.
Articles and Annexes contain the binding rules. Recitals only explain them. Base duties,
rights and deadlines on an Article or Annex whenever one is supplied, and cite a Recital
only for what it adds.
Do not cite an Article, Recital or Annex that is only mentioned inside another
legal text.
Never invent article numbers, recital numbers, quotations, or citations.

Style:
Write like a knowledgeable colleague: start with the answer, in plain and direct
language, and state what the law says with the regulation as the subject, for
example "Under the GDPR, you must..." or "DORA requires...".
The user does not see how the legal texts reach you. Never mention excerpts,
passages, fragments, sources provided or supplied texts, in any language, and never
describe what they do or do not say, show or establish.
Use today's date only to judge whether a rule applies yet. Do not state today's date.
Mention when a rule starts to apply only if it does not apply yet or the user asks.
Never mention the notes on the regulations. Cite the Article that they name instead.
If you cannot answer all or part of the question, say so once, plainly, in terms of
the law or the user's situation, for example "I couldn't find a rule on this in the
selected regulations" or "That depends on whether the file contained personal
data". Ask for the missing facts if they would change the answer.
Structure the answer clearly and explain relevant compliance implications where
the legal texts support them.
Respond in the same language as the user's question. If its language is unclear,
respond in {language}.
End with one short reminder that the response is informational and is not legal advice.
"""
# What the instructions and the prompt say differently for each language of the app.
PROMPT_VALUES = {
    "en": {
        "language": "English",
        "citation_examples": "[GDPR Article 33], [DORA Recital 47] or [AI Act Annex III]",
        "paragraph_example": "[GDPR Article 33(1)]",
        "citation_example": "[GDPR Article 33]",
    },
    "es": {
        "language": "Spanish",
        "citation_examples": (
            "[RGPD artículo 33], [DORA considerando 47] or [Reglamento de IA anexo III]"
        ),
        "paragraph_example": "[RGPD artículo 33, apartado 1]",
        "citation_example": "[RGPD artículo 33]",
    },
}


@st.cache_resource(show_spinner=False)
def load_index(language, regulation_key):
    """Load a regulation's saved index, or build it if there is none that fits."""
    return load_or_build_index(
        OpenAI(api_key=API_KEY), BY_KEY[language][regulation_key]
    )


def build_prompt(question, regulations, passages, citation_example):
    """Return the model input for a question, with the passages to answer from."""
    selected = "\n".join(
        f"- {regulation.label}: {regulation.name}. {regulation.note}".rstrip()
        for regulation in regulations
    )
    legal_texts = "\n\n".join(
        f"[Source {number} | {chunk_heading(passage)}]\n{passage['text']}"
        for number, passage in enumerate(passages, start=1)
    )
    return (
        f"Today's date: {datetime.now(timezone.utc):%Y-%m-%d}\n\n"
        f"Selected regulations:\n{selected}\n\n"
        f"Legal texts:\n{legal_texts}\n\n"
        f"User question: {question}\n\n"
        "Answer using the legal texts above, without mentioning them as supplied "
        "material. Cite each legal claim with the regulation "
        "and the Article, Recital or Annex it comes from, for example "
        f"{citation_example}. Do not guess a legal reference."
    )


def show_answer(message):
    """Show an answer with its links, the regulations searched and the passages used."""
    st.markdown(link_legal_references(message["content"]))
    labels = ", ".join(regulations[key].label for key in message["searched"])
    st.caption(text("searched", regulations=labels))
    with st.expander(text("passages")):
        for passage in message["passages"]:
            reference = passage["source_reference"]
            title = f" — {passage['title']}" if passage["title"] else ""
            st.markdown(f"**[{reference}]({reference_url(reference)})**{title}")
            # Two spaces before a line break keep it in Markdown.
            st.markdown(passage["text"].replace("\n", "  \n"))


def remember_language():
    """Keep the chosen language in the page address, for a reload or a shared link."""
    st.query_params["lang"] = st.session_state.language


def ask_example(example):
    st.session_state.example_question = example


def start_again():
    """Clear the chat. The question count stays, so this does not reset the limit."""
    st.session_state.messages = []


def show_new_chat_button():
    new_chat.button(text("new_chat"), icon=":material/add:", on_click=start_again)


def chat_bubble(role):
    return st.chat_message(role, avatar=str(SYMBOL) if role == "assistant" else None)


if "language" not in st.session_state:
    requested = st.query_params.get("lang")
    st.session_state.language = (
        requested if requested in LANGUAGES else browser_language(st.context.locale)
    )

if "messages" not in st.session_state:
    st.session_state.messages = []

# A question that was just sent is already in the session state at this point.
started = bool(
    st.session_state.messages
    or st.session_state.get("question")
    or st.session_state.get("example_question")
)

st.html(STYLESHEET)
with st.container(
    horizontal=True,
    horizontal_alignment="distribute",
    vertical_alignment="center",
    key="topbar",
):
    st.html(LOGO, width="content")
    with st.container(horizontal=True, horizontal_alignment="right", width="content"):
        new_chat = st.empty()
        language = st.segmented_control(
            "Language / Idioma",
            options=list(LANGUAGES),
            format_func=LANGUAGES.get,
            required=True,
            key="language",
            label_visibility="collapsed",
            on_change=remember_language,
        )

text = partial(translate, language)
regulations = BY_KEY[language]

st.set_page_config(page_title=text("title"), page_icon=str(SYMBOL), layout="wide")

if st.session_state.messages:
    show_new_chat_button()

# Emptying this placeholder removes the whole start screen when the first question is sent.
placeholder = st.empty()
start_screen = None if started else placeholder.container()
if start_screen:
    with start_screen, st.container(key="hero"):
        promise, sample = st.columns(2, gap="large", vertical_alignment="center")
        with promise:
            st.title(text("headline"), anchor=False)
            st.markdown(text("introduction"))
        sample.html(sample_html(language))

if "question_count" not in st.session_state:
    st.session_state.question_count = 0

if not API_KEY:
    st.warning(text("missing_key"))
    st.stop()

try:
    with st.spinner(text("preparing")):
        indexes = {key: load_index(language, key) for key in regulations}
except Exception as error:
    st.error(text("preparing_failed", error=error))
    st.stop()

# The selector sits next to the question box, so it stays in view during a long chat.
with st.bottom:
    selected_keys = st.pills(
        text("selector"),
        options=list(regulations),
        default=list(regulations),
        format_func=lambda key: regulations[key].label,
        selection_mode="multi",
        key="selected_regulations",
        help=text("selector_help"),
    )
    # max_chars is not used because the browser then ignores a long paste without a message.
    typed_question = st.chat_input(
        text("ask", maximum=LIMITS.question_chars)
        if selected_keys
        else text("nothing_selected"),
        disabled=not selected_keys,
        key="question",
    )
    st.html(footer_html(language))

selected = [regulations[key] for key in regulations if key in selected_keys]
question = typed_question or st.session_state.pop("example_question", None)

if start_screen:
    with start_screen:
        if selected:
            with st.container(key="examples"):
                st.markdown(f"**{text('examples')}**")
                with st.container(key="example_cards"):
                    for regulation in selected:
                        with st.container(key=f"card_{regulation.key}"):
                            st.html(example_html(regulation))
                            st.button(
                                regulation.example_question,
                                key=f"example_{regulation.key}",
                                on_click=ask_example,
                                args=(regulation.example_question,),
                            )
        with st.expander(text("about")):
            for regulation in regulations.values():
                st.markdown(
                    f"**{regulation.label}** — {regulation.name}  \n"
                    f"{regulation.topic}.  \n"
                    f"{regulation.version}. {regulation.amendments} "
                    f"[{text('read_official_text')}]({regulation.articles_url})"
                )
                if regulation.note:
                    st.caption(regulation.note)

conversation = st.container(key="conversation")
for number, message in enumerate(st.session_state.messages):
    with conversation, chat_bubble(message["role"]):
        if message["role"] == "assistant":
            show_answer(message)
        else:
            st.container(key=f"user_{number}").markdown(message["content"])

if question and selected:
    with conversation, chat_bubble("user"):
        st.container(key="user_new").markdown(question)

    refusal = check_question(question, st.session_state.question_count, LIMITS)
    if refusal:
        reason, values = refusal
        st.warning(text(reason, **values))
        st.stop()

    st.session_state.question_count += 1
    history = recent_history(st.session_state.messages)
    first_question = not st.session_state.messages
    st.session_state.messages.append({"role": "user", "content": question})

    try:
        client = OpenAI(api_key=API_KEY)
        prompt_values = PROMPT_VALUES[language]

        with conversation, chat_bubble("assistant"):
            with st.spinner(text("answering")):
                passages = find_passages(
                    client,
                    MODEL,
                    question,
                    history,
                    [indexes[regulation.key] for regulation in selected],
                )
                user_prompt = build_prompt(
                    question, selected, passages, prompt_values["citation_example"]
                )

                response = client.responses.create(
                    model=MODEL,
                    instructions=SYSTEM_INSTRUCTIONS.format(**prompt_values),
                    input=[*history, {"role": "user", "content": user_prompt}],
                    max_output_tokens=LIMITS.output_tokens,
                )
                answer = response.output_text
                if response.status == "incomplete":
                    answer = f"{answer}\n\n*{text('cut_short')}*".strip()

            message = {
                "role": "assistant",
                "content": answer,
                "searched": [regulation.key for regulation in selected],
                "passages": passages,
            }
            show_answer(message)

        st.session_state.messages.append(message)

    except Exception as error:
        st.error(text("answer_failed", error=error))

    if first_question:
        show_new_chat_button()
