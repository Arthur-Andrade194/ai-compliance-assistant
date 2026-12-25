# AI Compliance Assistant

An educational AI assistant for regulatory and compliance research, currently focused on the Digital Operational Resilience Act (DORA).

## Current functionality

The app uses a Retrieval-Augmented Generation (RAG) pipeline:

1. Loads the English DORA regulation (Regulation (EU) 2022/2554) from `documents/DORA.pdf`, which is stored in this repository.
2. Extracts the PDF text and divides it into overlapping chunks.
3. Generates embeddings using OpenAI's `text-embedding-3-small`.
4. Retrieves the most relevant passages for each user question using cosine similarity: four for a first question, up to six for a follow-up, which is also searched together with the earlier questions.
5. Generates an answer grounded in the retrieved passages using the OpenAI Responses API. The last three exchanges are included, shortened, so follow-up questions keep their context.
6. Displays legal references with links to the cited Article or Recital in the official EUR-Lex document. A paragraph reference such as Article 6(1) links to its Article.

Users can open the app and ask questions directly. No PDF upload or manual indexing steps are required.

The DORA document and its embeddings are cached in memory for the lifetime of the running Streamlit app instance. If the Render service restarts or the cache is cleared, the app reads the PDF from the repository and indexes it again. Persistent precomputed vector storage is a future improvement.

## Technology

- Python
- Streamlit
- OpenAI Responses API
- OpenAI Embeddings API (`text-embedding-3-small`)
- pypdf for PDF text extraction
- NumPy for cosine similarity search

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

## Run the tests

The tests mock OpenAI, so they need no API key and cost nothing:

```bash
pip install pytest
pytest
```

## Deploy on Render

Create a **Web Service** connected to this GitHub repository.

Use these settings:

- **Runtime:** Python
- **Build command:** `pip install -r requirements.txt`
- **Start command:** `streamlit run app.py --server.port $PORT --server.address 0.0.0.0`

Add these environment variables in Render:

- `OPENAI_API_KEY`: your OpenAI API key
- `OPENAI_MODEL`: the model name supported by your OpenAI API account

Never commit a real API key to GitHub.

## Roadmap

1. Improve legal Article and Recital detection and citation accuracy.
2. Persist precomputed chunks and embeddings so they do not need to be regenerated after restarts.
3. Add more regulations, such as GDPR, NIS2, and the EU AI Act.
4. Add tests, security controls, and deployment hardening.

## Important notice

This project is an educational proof of concept. Its outputs are informational and do not constitute legal advice or a formal compliance assessment. The current version uses the English DORA PDF published on EUR-Lex and stored at `documents/DORA.pdf` in this repository. Do not rely on the assistant as a substitute for checking the official regulation.
