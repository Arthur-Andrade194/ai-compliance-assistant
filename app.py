import os

import numpy as np
import streamlit as st
from openai import OpenAI

from citations import link_legal_references, reference_url
from conversation import recent_history
from regulations import BY_KEY, REGULATIONS
from search_index import EMBEDDING_MODEL, chunk_heading, load_or_build_index
from usage_limits import UsageLimits, check_question


st.set_page_config(
    page_title="AI Compliance Assistant",
    page_icon="⚖️",
    layout="centered",
)

MODEL = os.getenv("OPENAI_MODEL", "gpt-6-luna")
API_KEY = os.getenv("OPENAI_API_KEY")
LIMITS = UsageLimits.from_environment()

# Passages kept per search. With several regulations selected, each one is searched
# separately, so a regulation with many similar passages cannot crowd out the others.
TOP_K = 4
TOP_K_PER_REGULATION = 3
# A follow-up runs two searches (question alone, question plus earlier questions).
# Duplicates are removed, so these are maximums.
FOLLOW_UP_TOP_K = 3
FOLLOW_UP_TOP_K_PER_REGULATION = 2

SYSTEM_INSTRUCTIONS = """
You are an AI Compliance Assistant helping users understand regulatory documents.
Answer using only the supplied document excerpts and the notes on the selected
regulations as your factual source.
If the excerpts do not contain enough information, say that the document excerpts
provided do not allow you to answer confidently. Do not fill gaps with assumptions
or outside knowledge.
Cite every material legal claim using the exact source reference supplied with
the excerpt. A citation always names the regulation and uses this exact format:
[GDPR Article 33], [DORA Recital 47] or [AI Act Annex III].
When the excerpt itself shows the paragraph or point number, you may add it to
the Article number, for example [GDPR Article 33(1)].
Put each citation in its own square brackets.
Do not cite an Article, Recital or Annex that is only mentioned inside the text of
an excerpt.
Never invent article numbers, recital numbers, quotations, or citations.
The excerpts come only from the regulations the user selected. When they come from
several regulations, say which regulation each statement is about, and never present
a rule of one regulation as a rule of another. Leave out regulations whose excerpts
are not relevant to the question. Do not conclude from missing excerpts that a
regulation has no rule on the subject.
Use earlier messages in the conversation only to understand what the user is
asking. They are not a factual source: support and cite every legal claim from the
excerpts supplied with the current question, even if an earlier answer stated it.
Respond in the same language as the user's question.
Structure the answer clearly and explain relevant compliance implications where
the excerpts support them.
Remind users that the response is informational and is not legal advice.
"""


@st.cache_resource(show_spinner=False)
def load_index(regulation_key):
    """Load a regulation's saved index, or build it if there is none that fits."""
    return load_or_build_index(OpenAI(api_key=API_KEY), BY_KEY[regulation_key])


def embed_queries(client, queries):
    """Return the embedding of each query."""
    response = client.embeddings.create(
        model=EMBEDDING_MODEL,
        input=queries,
    )
    return [np.array(item.embedding, dtype=np.float32) for item in response.data]


def search_similar_chunks(query_vectors, chunks, embeddings, top_k):
    """Return the top_k most similar chunks for each query, without duplicates.

    Results of the queries are interleaved, best matches first.
    """
    document_matrix = np.array(embeddings, dtype=np.float32)
    document_norms = np.linalg.norm(document_matrix, axis=1)

    rankings = []
    for query_vector in query_vectors:
        dot_products = document_matrix @ query_vector
        denominators = document_norms * np.linalg.norm(query_vector)
        similarities = np.divide(
            dot_products,
            denominators,
            out=np.zeros_like(dot_products),
            where=denominators != 0,
        )
        best_indices = np.argsort(similarities)[::-1][:top_k]
        rankings.append(best_indices)

    # A dict keeps the first occurrence of each chunk, in order.
    best_indices = dict.fromkeys(index for same_rank in zip(*rankings) for index in same_rank)
    return [chunks[index] for index in best_indices]


def retrieve_passages(client, question, history, indexes):
    """Find passages in each index, using earlier questions to resolve follow-ups.

    A follow-up is searched both alone and together with the earlier questions, so
    "what about small firms?" keeps its topic and a change of topic still works.
    """
    earlier_questions = [
        message["content"] for message in history if message["role"] == "user"
    ]
    if earlier_questions:
        queries = ["\n".join([*earlier_questions, question]), question]
        top_k = FOLLOW_UP_TOP_K if len(indexes) == 1 else FOLLOW_UP_TOP_K_PER_REGULATION
    else:
        queries = [question]
        top_k = TOP_K if len(indexes) == 1 else TOP_K_PER_REGULATION

    query_vectors = embed_queries(client, queries)
    return [
        chunk
        for index in indexes
        for chunk in search_similar_chunks(
            query_vectors,
            index["document_chunks"],
            index["document_embeddings"],
            top_k,
        )
    ]


def build_prompt(question, regulations, passages):
    """Return the model input for a question, with the passages to answer from."""
    selected = "\n".join(
        f"- {regulation.label}: {regulation.name}. {regulation.note}".rstrip()
        for regulation in regulations
    )
    excerpts = "\n\n".join(
        f"[Source {number} | {chunk_heading(passage)}]\n{passage['text']}"
        for number, passage in enumerate(passages, start=1)
    )
    return (
        f"Selected regulations:\n{selected}\n\n"
        f"Document excerpts:\n{excerpts}\n\n"
        f"User question: {question}\n\n"
        "Answer using the excerpts above. Cite each legal claim with the regulation "
        "and the Article, Recital or Annex of its excerpt, for example "
        "[GDPR Article 33]. Do not guess a legal reference."
    )


def show_answer(message):
    """Show an answer with its links, the regulations searched and the passages used."""
    st.markdown(link_legal_references(message["content"]))
    st.caption(f"Searched: {', '.join(message['searched'])}")
    with st.expander("Source passages"):
        for passage in message["passages"]:
            reference = passage["source_reference"]
            title = f" — {passage['title']}" if passage["title"] else ""
            st.markdown(f"**[{reference}]({reference_url(reference)})**{title}")
            # Two spaces before a line break keep it in Markdown.
            st.markdown(passage["text"].replace("\n", "  \n"))


def ask_example(example):
    st.session_state.example_question = example


st.title("AI Compliance Assistant")
st.markdown(
    "Ask a question about EU digital regulation. Answers cite the exact Article, "
    "Recital or Annex and link to the official text."
)

if "messages" not in st.session_state:
    st.session_state.messages = []

if "question_count" not in st.session_state:
    st.session_state.question_count = 0

if not API_KEY:
    st.warning(
        "The OpenAI API key is not configured. "
        "Add OPENAI_API_KEY to the environment variables in Render."
    )
    st.stop()

try:
    with st.spinner("Preparing the regulations (this happens automatically)..."):
        all_indexes = {
            regulation.key: load_index(regulation.key) for regulation in REGULATIONS
        }
except Exception as error:
    st.error(f"Could not prepare the regulations: {error}")
    st.stop()

with st.expander("About the regulations"):
    for regulation in REGULATIONS:
        st.markdown(
            f"**{regulation.label}** — {regulation.name}  \n"
            f"{regulation.topic}.  \n"
            f"{regulation.version}. {regulation.amendments} "
            f"[Read it on EUR-Lex]({regulation.articles_url})"
        )
        if regulation.note:
            st.caption(regulation.note)

# The selector sits next to the question box, so it stays in view during a long chat.
with st.bottom:
    selected_keys = st.pills(
        "Regulations to search",
        options=list(BY_KEY),
        default=list(BY_KEY),
        format_func=lambda key: BY_KEY[key].label,
        selection_mode="multi",
        key="selected_regulations",
        help="Click a regulation to include it or leave it out.",
    )
    # max_chars is not used because the browser then ignores a long paste without a message.
    typed_question = st.chat_input(
        f"Ask a question (up to {LIMITS.question_chars:,} characters)..."
        if selected_keys
        else "Select at least one regulation above",
        disabled=not selected_keys,
    )

selected = [regulation for regulation in REGULATIONS if regulation.key in selected_keys]
question = typed_question or st.session_state.pop("example_question", None)

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        if message["role"] == "assistant":
            show_answer(message)
        else:
            st.markdown(message["content"])

if selected and not question and not st.session_state.messages:
    st.markdown("**Try one of these:**")
    for regulation in selected:
        st.button(
            regulation.example_question,
            key=f"example_{regulation.key}",
            on_click=ask_example,
            args=(regulation.example_question,),
        )

if question and selected:
    with st.chat_message("user"):
        st.markdown(question)

    refusal = check_question(question, st.session_state.question_count, LIMITS)
    if refusal:
        st.warning(refusal)
        st.stop()

    st.session_state.question_count += 1
    history = recent_history(st.session_state.messages)
    st.session_state.messages.append({"role": "user", "content": question})

    try:
        client = OpenAI(api_key=API_KEY)

        with st.chat_message("assistant"):
            with st.spinner("Finding relevant passages and preparing an answer..."):
                passages = retrieve_passages(
                    client,
                    question,
                    history,
                    [all_indexes[regulation.key] for regulation in selected],
                )
                user_prompt = build_prompt(question, selected, passages)

                response = client.responses.create(
                    model=MODEL,
                    instructions=SYSTEM_INSTRUCTIONS,
                    input=[*history, {"role": "user", "content": user_prompt}],
                    max_output_tokens=LIMITS.output_tokens,
                )
                answer = response.output_text
                if response.status == "incomplete":
                    answer = (
                        f"{answer}\n\n*This answer was cut short. "
                        "Try a narrower question.*"
                    ).strip()

            message = {
                "role": "assistant",
                "content": answer,
                "searched": [regulation.label for regulation in selected],
                "passages": passages,
            }
            show_answer(message)

        st.session_state.messages.append(message)

    except Exception as error:
        st.error(f"Could not generate a document-based response: {error}")
