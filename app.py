import os
import re
from pathlib import Path

import numpy as np
import streamlit as st
from openai import OpenAI
from pypdf import PdfReader


st.set_page_config(
    page_title="AI Compliance Assistant",
    page_icon="⚖️",
    layout="centered",
)

MODEL = os.getenv("OPENAI_MODEL", "gpt-6-luna")
API_KEY = os.getenv("OPENAI_API_KEY")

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
When the excerpt itself shows the paragraph or point number, you may add it to
the Article number, for example [Article 6(1), PDF page 30].
Use earlier messages in the conversation only to understand what the user is
asking. They are not a factual source: support and cite every legal claim from the
excerpts supplied with the current question, even if an earlier answer stated it.
Respond in the same language as the user's question.
Structure the answer clearly and explain relevant compliance implications where
the excerpts support them.
Remind users that the response is informational and is not legal advice.
"""

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
EMBEDDING_MODEL = "text-embedding-3-small"
EMBEDDING_BATCH_SIZE = 64

TOP_K = 4
# For a follow-up, passages kept from each of the two searches (question alone,
# question plus earlier questions). Duplicates are removed, so this is a maximum.
FOLLOW_UP_TOP_K = 3

# Limits on the chat history sent with each question, to control cost.
MAX_HISTORY_EXCHANGES = 3
MAX_HISTORY_QUESTION_CHARS = 500
MAX_HISTORY_ANSWER_CHARS = 1500

EUR_LEX_URL = "https://eur-lex.europa.eu/eli/reg/2022/2554/oj/eng"
# EUR-Lex anchor prefix and highest number for each kind of reference in DORA.
EUR_LEX_ANCHORS = {"Article": ("art", 64), "Recital": ("rct", 106)}
LEGAL_CITATION = re.compile(
    r"\[(?P<label>(?P<kind>Article|Recital)\s+(?P<number>\d+)"
    r"(?:\s*\([0-9A-Za-z]+\))*"  # paragraph and points, such as (1)(a)
    r",\s*PDF pages?\s+\d+(?:\s*[-–]\s*\d+)?)\]"
    r"(?!\()"  # already a link
)


def split_text_into_chunks(text, page_number, source_reference, source_type,
                           chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    """Split a text section into overlapping chunks with legal source metadata."""
    chunks = []
    start = 0

    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunk_text = text[start:end].strip()

        if chunk_text:
            chunks.append(
                {
                    "text": chunk_text,
                    "page": page_number,
                    "source_reference": source_reference,
                    "source_type": source_type,
                }
            )

        if end == len(text):
            break

        start = end - overlap

    return chunks


def create_document_chunks(pages):
    """Create chunks while tracking Article and Recital headings across PDF pages."""
    all_chunks = []
    current_article = None
    current_recital = None
    article_heading = re.compile(r"^\s*Article\s+(\d+[A-Za-z]?)\s*$", re.IGNORECASE)
    recital_heading = re.compile(r"^\s*\((\d{1,3})\)\s*$")

    for page_number, page_text in enumerate(pages, start=1):
        if not page_text.strip():
            continue

        sections = []
        section_lines = []

        def save_section():
            section_text = "\n".join(section_lines).strip()
            if section_text:
                if current_article:
                    source_type = "article"
                    source_reference = f"Article {current_article}"
                elif current_recital:
                    source_type = "recital"
                    source_reference = f"Recital {current_recital}"
                else:
                    source_type = "unidentified"
                    source_reference = "Unidentified section"

                sections.append(
                    (section_text, source_reference, source_type)
                )

        for line in page_text.splitlines():
            article_match = article_heading.match(line)
            recital_match = recital_heading.match(line)

            if article_match:
                save_section()
                section_lines = []
                current_article = article_match.group(1)
                current_recital = None
                section_lines.append(line)
            elif recital_match and current_article is None:
                save_section()
                section_lines = []
                current_recital = recital_match.group(1)
                section_lines.append(line)
            else:
                section_lines.append(line)

        save_section()

        for section_text, source_reference, source_type in sections:
            all_chunks.extend(
                split_text_into_chunks(
                    section_text,
                    page_number,
                    source_reference,
                    source_type,
                )
            )

    return all_chunks


def link_legal_references(answer):
    """Link Article/Recital citations to that provision in the official EUR-Lex text.

    Paragraph references link to their Article. References to provisions that DORA
    does not contain are left as plain text.
    """

    def add_link(match):
        anchor, highest_number = EUR_LEX_ANCHORS[match["kind"]]
        number = int(match["number"])
        if not 1 <= number <= highest_number:
            return match[0]
        return f"[{match['label']}]({EUR_LEX_URL}#{anchor}_{number})"

    return LEGAL_CITATION.sub(add_link, answer)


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


def generate_embeddings(client, chunks):
    """Generate an embedding vector for each chunk, in batches."""
    vectors = []

    for start in range(0, len(chunks), EMBEDDING_BATCH_SIZE):
        batch = chunks[start : start + EMBEDDING_BATCH_SIZE]
        texts = [chunk["text"] for chunk in batch]

        response = client.embeddings.create(
            model=EMBEDDING_MODEL,
            input=texts,
        )

        vectors.extend(item.embedding for item in response.data)

    return vectors


@st.cache_resource(show_spinner=False)
def load_dora_index():
    """Load the DORA PDF from the repository and prepare its searchable index."""
    pdf_path = Path(__file__).resolve().parent / "documents" / "DORA.pdf"

    if not pdf_path.is_file():
        raise FileNotFoundError(
            "DORA PDF not found. Make sure documents/DORA.pdf is committed to GitHub."
        )

    if pdf_path.stat().st_size == 0:
        raise ValueError("The DORA PDF file is empty.")

    with pdf_path.open("rb") as pdf_file:
        reader = PdfReader(pdf_file)
        pages = [page.extract_text() or "" for page in reader.pages]
        document_pages = len(reader.pages)

    if not any(page.strip() for page in pages):
        raise ValueError("The official DORA PDF contains no extractable text.")

    chunks = create_document_chunks(pages)
    if not chunks:
        raise ValueError("No text chunks could be created from the DORA PDF.")

    client = OpenAI(api_key=API_KEY)
    embeddings = generate_embeddings(client, chunks)

    return {
        "document_name": "Regulation (EU) 2022/2554 (DORA)",
        "document_pages": document_pages,
        "document_chunks": chunks,
        "document_embeddings": embeddings,
    }


def search_similar_chunks(client, queries, chunks, embeddings, top_k=TOP_K):
    """Return the top_k most similar chunks for each query, without duplicates.

    Results of the queries are interleaved, best matches first.
    """
    response = client.embeddings.create(
        model=EMBEDDING_MODEL,
        input=queries,
    )

    document_matrix = np.array(embeddings, dtype=np.float32)
    document_norms = np.linalg.norm(document_matrix, axis=1)

    rankings = []
    for item in response.data:
        query_vector = np.array(item.embedding, dtype=np.float32)
        dot_products = document_matrix @ query_vector
        denominators = document_norms * np.linalg.norm(query_vector)
        similarities = np.divide(
            dot_products,
            denominators,
            out=np.zeros_like(dot_products),
            where=denominators != 0,
        )
        best_indices = np.argsort(similarities)[::-1][:top_k]
        rankings.append([(index, float(similarities[index])) for index in best_indices])

    best_similarity = {}
    for same_rank in zip(*rankings):
        for index, similarity in same_rank:
            best_similarity[index] = max(similarity, best_similarity.get(index, similarity))

    return [
        {**chunks[index], "similarity": similarity}
        for index, similarity in best_similarity.items()
    ]


def retrieve_passages(client, question, history, chunks, embeddings):
    """Find passages for a question, using earlier questions to resolve follow-ups.

    A follow-up is searched both alone and together with the earlier questions, so
    "what about small firms?" keeps its topic and a change of topic still works.
    """
    earlier_questions = [
        message["content"] for message in history if message["role"] == "user"
    ]
    if not earlier_questions:
        return search_similar_chunks(client, [question], chunks, embeddings)

    question_with_context = "\n".join([*earlier_questions, question])
    return search_similar_chunks(
        client,
        [question_with_context, question],
        chunks,
        embeddings,
        top_k=FOLLOW_UP_TOP_K,
    )


st.title("AI Compliance Assistant")
st.caption("An AI-powered assistant for regulatory and compliance research.")
st.markdown(
    "Currently indexed regulation: **DORA — Regulation (EU) 2022/2554**. "
    f"[Open the official text on EUR-Lex]({EUR_LEX_URL})."
)

if "messages" not in st.session_state:
    st.session_state.messages = []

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
        "The index is cached in memory for this running app instance."
    )

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        content = message["content"]
        if message["role"] == "assistant":
            content = link_legal_references(content)
        st.markdown(content)

question = st.chat_input("Ask a question about DORA...")

if question:
    history = recent_history(st.session_state.messages)
    st.session_state.messages.append({"role": "user", "content": question})

    with st.chat_message("user"):
        st.markdown(question)

    try:
        client = OpenAI(api_key=API_KEY)

        with st.chat_message("assistant"):
            with st.spinner("Finding relevant passages and preparing an answer..."):
                retrieved_chunks = retrieve_passages(
                    client,
                    question,
                    history,
                    dora_index["document_chunks"],
                    dora_index["document_embeddings"],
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
                    input=[*history, {"role": "user", "content": user_prompt}],
                )
                answer = response.output_text
                st.markdown(link_legal_references(answer))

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
