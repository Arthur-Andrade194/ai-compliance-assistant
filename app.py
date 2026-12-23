import os

import streamlit as st
from openai import OpenAI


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
For now, you do not have access to an uploaded regulatory document or a verified legal knowledge base.
Do not invent legal citations or claim that a requirement appears in a specific article unless the source is provided.
Explain uncertainty and remind users that responses are informational, not legal advice.
"""


st.title("AI Compliance Assistant")
st.caption("An AI-powered assistant for regulatory and compliance research.")

st.info(
    "Initial prototype: this version connects to the OpenAI API. "
    "PDF analysis and source-based RAG will be added in a later stage."
)

if not API_KEY:
    st.warning(
        "The OpenAI API key is not configured. "
        "Add OPENAI_API_KEY to the environment variables in Render."
    )

if "messages" not in st.session_state:
    st.session_state.messages = []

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
