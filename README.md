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

## Saved search index

The embeddings are saved in `.index/dora.npz`, which is not committed to Git. A later start reads that file instead of paying OpenAI to embed the PDF again. The app embeds the PDF again only when the text chunks or the embedding model change, which covers a new PDF, new chunk settings and changes to the chunking code. A missing or damaged file is rebuilt automatically.

`python build_index.py` creates the file ahead of time.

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

The tests use a fake OpenAI client, so they need no API key. GitHub Actions runs them on every pull request.

```bash
pip install -r requirements-dev.txt
pytest
```

## Deploy on Render

Create a **Web Service** connected to this GitHub repository.

Use these settings:

- **Runtime:** Python
- **Build command:** `pip install -r requirements.txt && python build_index.py`
- **Start command:** `streamlit run app.py --server.port $PORT --server.address 0.0.0.0`

Add these environment variables in Render:

- `OPENAI_API_KEY`: your OpenAI API key
- `OPENAI_MODEL`: the model name supported by your OpenAI API account

The build command creates the search index because Render's default filesystem is ephemeral: a file that the running app writes is lost when the service restarts or, on the free plan, spins down. Files created by the build are part of the deployed app, so every start finds the index. This needs no persistent disk, which the free plan does not offer. Each deploy may embed the PDF once. If the build cannot create the index, the deploy fails and the previous version keeps running.

With the old build command the app still works, but it embeds the PDF again after each restart.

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
2. Add more regulations, such as GDPR, NIS2, and the EU AI Act.
3. Add security controls and deployment hardening.

## Important notice

This project is an educational proof of concept. Its outputs are informational and do not constitute legal advice or a formal compliance assessment. The current version uses the English DORA PDF published on EUR-Lex and stored at `documents/DORA.pdf` in this repository. Do not rely on the assistant as a substitute for checking the official regulation.
