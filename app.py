import os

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
You are an AI Compliance Assistant.
Help users understand regulatory and compliance topics clearly.
The uploaded document may be extracted by the application, but it is not yet
connected to the question-answering process. Do not claim that you have searched
or relied on its contents.
Do not invent legal citations or claim that a requirement appears in a specific
article unless the source is provided in the conversation.
Explain uncertainty and remind users that responses are informational, not legal advice.
"""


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
                    st.success("PDF text extracted successfully.")

            except Exception as error:
                st.error(f"Could not read this PDF: {error}")

    if st.session_state.document_text:
        st.write(f"**Loaded:** {st.session_state.document_name}")
        st.write(f"**Pages:** {st.session_state.document_pages}")
        st.write(f"**Extracted characters:** {len(st.session_state.document_text):,}")
        with st.expander("Preview extracted text"):
            st.text(st.session_state.document_text[:4000])


if not API_KEY:
    st.warning(
        "The OpenAI API key is not configured. "
        "Add OPENAI_API_KEY to the environment variables in Render."
    )

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

question = st.chat_input("Ask a compliance question...")

if question:
    st.session_state.messages.append({"role": "user", "content": question})

    with st.chat_message("user"):
        st.markdown(question)

    if not API_KEY:
        st.error("OpenAI API key is missing. Configure it in Render and redeploy.")
    else:
        try:
            client = OpenAI(api_key=API_KEY)

            with st.chat_message("assistant"):
                with st.spinner("Generating response..."):
                    response = client.responses.create(
                        model=MODEL,
                        instructions=SYSTEM_INSTRUCTIONS,
                        input=st.session_state.messages,
                    )
                    answer = response.output_text
                    st.markdown(answer)

            st.session_state.messages.append(
                {"role": "assistant", "content": answer}
            )

        except Exception as error:
            st.error(f"Could not generate a response: {error}")
