import os
import re
from pathlib import Path

import numpy as np
import streamlit as st
from openai import OpenAI
from pypdf import PdfReader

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

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
EMBEDDING_MODEL = "text-embedding-3-small"
EMBEDDING_BATCH_SIZE = 64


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
    last_recital = 0
    article_heading = re.compile(r"^\s*Article\s+(\d+[A-Za-z]?)\s*$", re.IGNORECASE)
    # The PDF puts the Recital text on the same line as its number, and page
    # footnotes look identical: "(3) The ESRB..." vs "(3) Position of the...".
    # Recitals are therefore only accepted in strict numerical order.
    numbered_line = re.compile(r"^\s*\((\d{1,3})\)(?:\s|$)")
    recitals_end = re.compile(r"^\s*HAVE ADOPTED THIS REGULATION")

    for page_number, page_text in enumerate(pages, start=1):
        if not page_text.strip():
            continue

        sections = []
        section_lines = []
        in_footnotes = False

        def save_section():
            section_text = "\n".join(section_lines).strip()
            if section_text:
                if current_article:
                    source_type = "article"
                    source_reference = f"Article {current_article}"
                elif current_recital and not in_footnotes:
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
            number_match = None
            if current_article is None and not in_footnotes:
                number_match = numbered_line.match(line)

            if article_match:
                save_section()
                section_lines = []
                current_article = article_match.group(1)
                current_recital = None
                section_lines.append(line)
            elif number_match and int(number_match.group(1)) == last_recital + 1:
                save_section()
                section_lines = []
                last_recital += 1
                current_recital = str(last_recital)
                section_lines.append(line)
            elif number_match and current_recital:
                # Out of sequence: the footnotes, which run to the end of the page.
                save_section()
                section_lines = [line]
                in_footnotes = True
            elif current_recital and recitals_end.match(line):
                save_section()
                section_lines = [line]
                current_recital = None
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
    """Turn identified Article/Recital citations into links to the official EUR-Lex text."""
    eur_lex_url = "https://eur-lex.europa.eu/eli/reg/2022/2554/oj/eng"

    return re.sub(
        r"\[((?:Article|Recital)\s+\d+[A-Za-z]?),\s*(PDF page\s+\d+)\]",
        lambda match: f"[{match.group(1)}, {match.group(2)}]({eur_lex_url})",
        answer,
    )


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
        "The index is cached in memory for this running app instance."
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
