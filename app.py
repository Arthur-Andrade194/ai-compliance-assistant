import os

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
Cite supporting passages using their supplied PDF page references, for example
[PDF page 32]. Mention an article number only when it is explicitly identifiable
in the supplied excerpts. Do not invent article numbers, quotations, or citations.
Respond in the same language as the user's question.
Structure the answer clearly and explain relevant compliance implications where
the excerpts support them.
Remind users that the response is informational and is not legal advice.
"""

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
EMBEDDING_MODEL = "text-embedding-3-small"
EMBEDDING_BATCH_SIZE = 64


def split_text_into_chunks(text, page_number, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    """Split one PDF page into overlapping text chunks."""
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
                }
            )

        if end == len(text):
            break

        start = end - overlap

    return chunks


def create_document_chunks(pages):
    """Create page-aware chunks from a list of extracted PDF page texts."""
    all_chunks = []

    for page_number, page_text in enumerate(pages, start=1):
        if page_text.strip():
            all_chunks.extend(
                split_text_into_chunks(page_text, page_number)
            )

    return all_chunks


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

st.info(
    "Prototype stage: the app can now extract text from a PDF. "
    "Document-based answers (RAG) are the next development step."
)

if "messages" not in st.session_state:
    st.session_state.messages = []

if "document_text" not in st.session_state:
    st.session_state.document_text = ""

if "document_name" not in st.session_state:
    st.session_state.document_name = ""

if "document_pages" not in st.session_state:
    st.session_state.document_pages = 0

if "document_chunks" not in st.session_state:
    st.session_state.document_chunks = []

if "document_embeddings" not in st.session_state:
    st.session_state.document_embeddings = []


with st.expander("Regulatory document", expanded=True):
    uploaded_file = st.file_uploader(
        "Upload a regulatory PDF",
        type=["pdf"],
        help="For this prototype, use public regulatory documents only.",
    )

    if uploaded_file is not None:
        if st.button("Extract PDF text", type="primary"):
            try:
                reader = PdfReader(uploaded_file)
                extracted_pages = [
                    page.extract_text() or "" for page in reader.pages
                ]
                extracted_text = "\n\n".join(extracted_pages).strip()

                if not extracted_text:
                    st.error(
                        "No selectable text was found. The PDF may be scanned "
                        "and require OCR, which is not supported yet."
                    )
                else:
                    st.session_state.document_text = extracted_text
                    st.session_state.document_name = uploaded_file.name
                    st.session_state.document_pages = len(reader.pages)
                    st.session_state.document_chunks = create_document_chunks(
                        extracted_pages
                    )
                    st.session_state.document_embeddings = []
                    st.success("PDF text extracted and divided into chunks.")

            except Exception as error:
                st.error(f"Could not read this PDF: {error}")

    if st.session_state.document_text:
        st.write(f"**Loaded:** {st.session_state.document_name}")
        st.write(f"**Pages:** {st.session_state.document_pages}")
        st.write(f"**Extracted characters:** {len(st.session_state.document_text):,}")
        st.write(f"**Chunks created:** {len(st.session_state.document_chunks):,}")
        st.write("**Chunk settings:** 1,000 characters with 150-character overlap")

        with st.expander("Preview first chunks"):
            for index, chunk in enumerate(st.session_state.document_chunks[:3], start=1):
                st.markdown(
                    f"**Chunk {index} — PDF page {chunk['page']}**"
                )
                st.text(chunk["text"])

        if API_KEY and st.button("Generate embeddings", type="primary"):
            try:
                client = OpenAI(api_key=API_KEY)
                with st.spinner("Generating embeddings for the document..."):
                    st.session_state.document_embeddings = generate_embeddings(
                        client,
                        st.session_state.document_chunks,
                    )
                st.success("Embeddings generated successfully.")
            except Exception as error:
                st.session_state.document_embeddings = []
                st.error(f"Could not generate embeddings: {error}")

        if st.session_state.document_embeddings:
            vector_dimensions = len(st.session_state.document_embeddings[0])
            st.write(
                f"**Embeddings generated:** "
                f"{len(st.session_state.document_embeddings):,}"
            )
            st.write(f"**Dimensions per embedding:** {vector_dimensions}")
            st.caption(
                "Each vector represents one text chunk. Vectors are currently "
                "kept in session memory and are not permanently stored."
            )

            st.subheader("Test semantic search")
            search_question = st.text_input(
                "Enter a question to search the document:",
                key="semantic_search_question",
            )

            if st.button("Find relevant chunks") and search_question.strip():
                try:
                    client = OpenAI(api_key=API_KEY)
                    with st.spinner("Searching the document..."):
                        results = search_similar_chunks(
                            client,
                            search_question,
                            st.session_state.document_chunks,
                            st.session_state.document_embeddings,
                            top_k=4,
                        )

                    st.success("Most relevant passages found.")
                    for rank, result in enumerate(results, start=1):
                        st.markdown(
                            f"**Result {rank} — PDF page {result['page']}**"
                        )
                        st.caption(
                            f"Cosine similarity: {result['similarity']:.4f}"
                        )
                        st.write(result["text"])
                        st.divider()

                except Exception as error:
                    st.error(f"Could not search the document: {error}")



if not API_KEY:
    st.warning(
        "The OpenAI API key is not configured. "
        "Add OPENAI_API_KEY to the environment variables in Render."
    )

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

question = st.chat_input("Ask a question about your uploaded document...")

if question:
    st.session_state.messages.append({"role": "user", "content": question})

    with st.chat_message("user"):
        st.markdown(question)

    if not API_KEY:
        st.error("OpenAI API key is missing. Configure it in Render and redeploy.")
    elif not st.session_state.document_embeddings:
        st.warning("Upload a PDF, extract its text, and generate embeddings before asking questions.")
    else:
        try:
            client = OpenAI(api_key=API_KEY)

            with st.chat_message("assistant"):
                with st.spinner("Finding relevant passages and preparing an answer..."):
                    retrieved_chunks = search_similar_chunks(
                        client,
                        question,
                        st.session_state.document_chunks,
                        st.session_state.document_embeddings,
                        top_k=4,
                    )

                    context_parts = []
                    for index, chunk in enumerate(retrieved_chunks, start=1):
                        context_parts.append(
                            f"[Source {index} | PDF page {chunk['page']} | "
                            f"similarity {chunk['similarity']:.4f}]\\n"
                            f"{chunk['text']}"
                        )

                    document_context = "\\n\\n".join(context_parts)
                    user_prompt = (
                        f"Uploaded document: {st.session_state.document_name}\\n\\n"
                        f"Document excerpts:\\n{document_context}\\n\\n"
                        f"User question: {question}\\n\\n"
                        "Answer the question using the excerpts above. Include "
                        "PDF page citations for the claims you make."
                    )

                    response = client.responses.create(
                        model=MODEL,
                        instructions=SYSTEM_INSTRUCTIONS,
                        input=user_prompt,
                    )
                    answer = response.output_text
                    st.markdown(answer)

                    with st.expander("Retrieved source passages"):
                        for rank, chunk in enumerate(retrieved_chunks, start=1):
                            st.markdown(
                                f"**Source {rank} — PDF page {chunk['page']}**"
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
