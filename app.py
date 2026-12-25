import os

import numpy as np
import streamlit as st
from openai import OpenAI

from citations import link_legal_references
from dora_index import EMBEDDING_MODEL, load_or_build_index

from usage_limits import UsageLimits, check_question


st.set_page_config(
    page_title="AI Compliance Assistant",
    page_icon="⚖️",
    layout="centered",
)

MODEL = os.getenv("OPENAI_MODEL", "gpt-6-luna")
API_KEY = os.getenv("OPENAI_API_KEY")
LIMITS = UsageLimits.from_environment()

SYSTEM_INSTRUCTIONS = """
You are an AI Compliance Assistant helping users understand regulatory documents.
Answer using only the supplied document excerpts as your factual source.
If the excerpts do not contain enough information, say that the document excerpts
provided do not allow you to answer confidently. Do not fill gaps with assumptions
or outside knowledge.
Cite every material legal claim using the exact source reference supplied with
the excerpt, including the Article number or Recital number and the PDF page,
for example [Article 6, PDF page 30] or [Recital 47, PDF page 11].
Do not infer an Article or Recital number from a page number or from a passing
reference inside the text. If the source reference is unidentified, cite only
the PDF page, without explaining that the Article or Recital could not be identified.
Never invent article numbers, recital numbers, quotations, or citations.
When citing an identified Article or Recital, use this exact format:
[Article 6, PDF page 30] or [Recital 47, PDF page 11].
Respond in the same language as the user's question.
Structure the answer clearly and explain relevant compliance implications where
the excerpts support them.
Remind users that the response is informational and is not legal advice.
"""


@st.cache_resource(show_spinner=False)
def load_dora_index():
    """Load the saved DORA index, or build it if there is none that fits."""
    return load_or_build_index(OpenAI(api_key=API_KEY))


def search_similar_chunks(client, question, chunks, embeddings, top_k=4):
    """Return the most semantically similar chunks using cosine similarity."""
    question_response = client.embeddings.create(
        model=EMBEDDING_MODEL,
        input=[question],
    )
    question_vector = np.array(
        question_response.data[0].embedding,
        dtype=np.float32,
    )

    document_matrix = np.array(embeddings, dtype=np.float32)
    dot_products = document_matrix @ question_vector
    document_norms = np.linalg.norm(document_matrix, axis=1)
    question_norm = np.linalg.norm(question_vector)

    denominators = document_norms * question_norm
    similarities = np.divide(
        dot_products,
        denominators,
        out=np.zeros_like(dot_products),
        where=denominators != 0,
    )

    best_indices = np.argsort(similarities)[::-1][:top_k]

    return [
        {
            **chunks[index],
            "similarity": float(similarities[index]),
        }
        for index in best_indices
    ]


st.title("AI Compliance Assistant")
st.caption("An AI-powered assistant for regulatory and compliance research.")
st.markdown(
    "Currently indexed regulation: **DORA — Regulation (EU) 2022/2554**. "
    "[Open the official text on EUR-Lex]"
    "(https://eur-lex.europa.eu/eli/reg/2022/2554/oj/eng)."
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
    with st.spinner(
        "Preparing the DORA knowledge base (this happens automatically)..."
    ):
        dora_index = load_dora_index()
    st.success(
        f"DORA is ready — {dora_index['document_pages']} PDF pages and "
        f"{len(dora_index['document_chunks'])} text chunks indexed."
    )
except Exception as error:
    st.error(f"Could not prepare the DORA knowledge base: {error}")
    st.stop()

with st.expander("About the indexed document"):
    st.write("**Document:** Regulation (EU) 2022/2554 — DORA")
    st.write(f"**PDF pages:** {dora_index['document_pages']}")
    st.write(f"**Text chunks:** {len(dora_index['document_chunks']):,}")
    st.write("**Chunk settings:** 1,000 characters with 150-character overlap")
    st.caption(
        "The PDF is loaded from the documents/DORA.pdf file in the GitHub repository. "
        "The index is saved to disk and rebuilt only when the document, "
        "chunking or embedding model changes."
    )

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# max_chars is not used because the browser then ignores a long paste without a message.
question = st.chat_input(
    f"Ask a question about DORA (up to {LIMITS.question_chars:,} characters)..."
)

if question:
    with st.chat_message("user"):
        st.markdown(question)

    refusal = check_question(question, st.session_state.question_count, LIMITS)
    if refusal:
        st.warning(refusal)
        st.stop()

    st.session_state.question_count += 1
    st.session_state.messages.append({"role": "user", "content": question})

    try:
        client = OpenAI(api_key=API_KEY)

        with st.chat_message("assistant"):
            with st.spinner("Finding relevant passages and preparing an answer..."):
                retrieved_chunks = search_similar_chunks(
                    client,
                    question,
                    dora_index["document_chunks"],
                    dora_index["document_embeddings"],
                    top_k=4,
                )

                context_parts = []
                for index, chunk in enumerate(retrieved_chunks, start=1):
                    context_parts.append(
                        f"[Source {index} | {chunk['source_reference']} | "
                        f"PDF page {chunk['page']} | "
                        f"similarity {chunk['similarity']:.4f}]\n"
                        f"{chunk['text']}"
                    )

                document_context = "\n\n".join(context_parts)
                user_prompt = (
                    f"Regulation: {dora_index['document_name']}\n\n"
                    f"Document excerpts:\n{document_context}\n\n"
                    f"User question: {question}\n\n"
                    "Answer using the excerpts above. Cite each legal claim with the "
                    "provided Article or Recital reference and PDF page. "
                    "Do not guess a legal reference."
                )

                response = client.responses.create(
                    model=MODEL,
                    instructions=SYSTEM_INSTRUCTIONS,
                    input=user_prompt,
                    max_output_tokens=LIMITS.output_tokens,
                )
                answer = link_legal_references(response.output_text)
                if response.status == "incomplete":
                    answer = (
                        f"{answer}\n\n*This answer was cut short. "
                        "Try a narrower question.*"
                    ).strip()
                st.markdown(answer)

                with st.expander("Retrieved source passages"):
                    for rank, chunk in enumerate(retrieved_chunks, start=1):
                        st.markdown(
                            f"**Source {rank} — {chunk['source_reference']} — PDF page {chunk['page']}**"
                        )
                        st.caption(
                            f"Cosine similarity: {chunk['similarity']:.4f}"
                        )
                        st.write(chunk["text"])

        st.session_state.messages.append(
            {"role": "assistant", "content": answer}
        )

    except Exception as error:
        st.error(f"Could not generate a document-based response: {error}")
