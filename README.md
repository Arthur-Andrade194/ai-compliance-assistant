# AI Compliance Assistant

An educational prototype for exploring how AI can support regulatory and compliance research.

## Current status

The first version provides a Streamlit chat interface connected to the OpenAI API.

**This is not yet a RAG application.** PDF ingestion, embeddings, vector search, regulatory source retrieval, and document citations are planned for later iterations.

## Technology

- Python
- Streamlit
- OpenAI Responses API

## Run locally

1. Create and activate a Python virtual environment.
2. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. Set the environment variables:

   ```bash
   export OPENAI_API_KEY="your_api_key"
   export OPENAI_MODEL="gpt-6-luna"
   ```

4. Start the application:

   ```bash
   streamlit run app.py
   ```

## Deploy on Render

Create a **Web Service** connected to this GitHub repository.

Use these settings:

- **Runtime:** Python
- **Build command:** `pip install -r requirements.txt`
- **Start command:** `streamlit run app.py --server.port $PORT --server.address 0.0.0.0`

Add these environment variables in Render:

- `OPENAI_API_KEY`: your OpenAI API key
- `OPENAI_MODEL`: `gpt-6-luna`

Never commit a real API key to GitHub.

## Planned roadmap

1. Add PDF upload and text extraction.
2. Implement chunking, embeddings, and vector retrieval.
3. Build a RAG pipeline with source-grounded answers.
4. Add official regulatory materials such as GDPR, DORA, NIS2, and the EU AI Act.
5. Display references and relevant regulatory passages.
6. Add tests, security controls, and deployment documentation.

## Important notice

This project is an educational proof of concept. Its outputs are informational and do not constitute legal advice or a formal compliance assessment. Do not upload confidential, personal, or sensitive documents to this public demonstration.
