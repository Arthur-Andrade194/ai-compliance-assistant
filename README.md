# AI Compliance Assistant

An educational AI assistant for regulatory and compliance research, currently focused on the Digital Operational Resilience Act (DORA).

## Current functionality

The app uses a Retrieval-Augmented Generation (RAG) pipeline:

1. Loads the English DORA regulation (Regulation (EU) 2022/2554) from `documents/DORA.pdf`, which is stored in this repository.
2. Extracts the PDF text and divides it into overlapping chunks.
3. Generates embeddings using OpenAI's `text-embedding-3-small`.
4. Retrieves the four most relevant passages for each user question using cosine similarity.
5. Generates an answer grounded in the retrieved passages using the OpenAI Responses API.
6. Displays legal references with links to the official EUR-Lex document.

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

## Usage limits

The app has no login, so these limits restrict how much visitors can spend on OpenAI. Each one is an optional environment variable, read when the app starts:

| Variable | Default | What it limits |
| --- | --- | --- |
| `MAX_QUESTIONS_PER_SESSION` | 10 | Questions per browser session |
| `MAX_QUESTIONS_PER_DAY` | 100 | Questions per day from all visitors together, reset at midnight UTC |
| `MAX_QUESTION_CHARS` | 500 | Characters in one question |
| `MAX_OUTPUT_TOKENS` | 4000 | Tokens OpenAI may generate per answer, including reasoning tokens |

Setting either question limit to `0` stops all questions. An invalid value falls back to the default. A question counts as soon as it is accepted, even if the answer then fails.

What these limits do not protect against:

- **Restarts.** The counters are in memory, so a restart, redeploy, or Render spin-down resets the daily count.
- **Several instances.** Each running instance has its own daily count.
- **New sessions.** Reloading the page starts a new session. Only the daily limit applies across sessions.
- **One visitor using up the day.** Visitors are not identified, so one person can use the whole daily limit.
- **Indexing.** The app embeds the DORA PDF after each restart, and again on page loads while indexing keeps failing. These calls are not counted.
- **Other uses of the API key.** Only questions asked in this app are counted.

For a cap that survives all of these, set a [hard spend limit](https://developers.openai.com/api/docs/guides/spend-limits) in your OpenAI account. A spend alert only notifies you and does not stop requests.

## Run the tests

The tests use a fake OpenAI client, so they need no API key and cost nothing:

```bash
pip install -r requirements.txt pytest
python -m pytest
```

## Roadmap

1. Improve legal Article and Recital detection and citation accuracy.
2. Persist precomputed chunks and embeddings so they do not need to be regenerated after restarts.
3. Add more regulations, such as GDPR, NIS2, and the EU AI Act.
4. Add tests, security controls, and deployment hardening.

## Important notice

This project is an educational proof of concept. Its outputs are informational and do not constitute legal advice or a formal compliance assessment. The current version uses the English DORA PDF published on EUR-Lex and stored at `documents/DORA.pdf` in this repository. Do not rely on the assistant as a substitute for checking the official regulation.
