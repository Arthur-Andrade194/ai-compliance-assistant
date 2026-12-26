# AI Compliance Assistant

An educational AI assistant for regulatory and compliance research. It answers questions about DORA, the GDPR, NIS2 and the EU AI Act, and links every citation to the official text. It works in English and Spanish.

![The start screen of the app](docs/start-screen.png)

## Current functionality

The app uses a Retrieval-Augmented Generation (RAG) pipeline:

1. The visitor selects which regulations to search. All four are selected at first.
2. The model reads the list of Articles and Annexes of those regulations and picks up to eight that hold the rules for the question. It connects everyday words to legal ones, so "my excel sheet has been leaked" leads to the Articles on personal data breaches. References that do not exist are dropped, and the picked Articles are used in full.
3. An embedding search adds similar passages, using OpenAI's `text-embedding-3-small` and cosine similarity: four passages with one regulation selected, three from each with several. Recitals, which explain the rules but are not binding, get one of those places. If step 2 fails, this search works alone.
4. It generates an answer from those texts using the OpenAI Responses API. The last three exchanges are included, shortened, so follow-up questions keep their context.
5. Each citation names its regulation, such as GDPR Article 33(1), and links to that Article, Recital or Annex on EUR-Lex. A paragraph reference links to its Article.

## Languages

The app opens in Spanish if the browser's language is Spanish, and in English otherwise. The selector at the top changes it and adds the choice to the address, so `?lang=es` or `?lang=en` links straight to a version.

The language decides which official texts are searched. The Spanish version uses the official Spanish editions, not a translation of the English ones, and cites them the Spanish way, such as RGPD artículo 33, apartado 1. Answers are written in the language of the question. Earlier answers in a chat keep their language when it changes.

The interface texts are in `translations.py`.

## Look

- `.streamlit/config.toml` sets the colours and the fonts.
- `static/style.css` holds the rest of the styling, and `interface.py` the example on the start screen.
- The fonts, DM Sans and Manrope, are served by the app from `static/`, under the SIL Open Font License.

Some styles depend on Streamlit's internal element names, so `requirements.txt` accepts only 1.69 patch releases. Check the page when moving to a newer version.

## Official sources

All texts come from the Publications Office of the European Union, which also supplies EUR-Lex. Amendment status was checked on EUR-Lex on 25 December 2026.

| Regulation | Articles and Annexes | Recitals | Amended? |
| --- | --- | --- | --- |
| DORA, Regulation (EU) 2022/2554 | Official Journal, `32022R2554` | `32022R2554` | No |
| GDPR, Regulation (EU) 2016/679 | Consolidated 4 May 2016, `02016R0679-20160504` | `32016R0679` | No, corrected in 2018 |
| NIS2, Directive (EU) 2022/2555 | Consolidated 27 December 2022, `02022L2555-20221227` | `32022L2555` | No, corrected in 2023 |
| AI Act, Regulation (EU) 2024/1689 | Consolidated 27 July 2026, `02024R1689-20260727` | `32024R1689` | Yes, by Regulation (EU) 2026/1744, included |

The Spanish version uses the Spanish edition of the same documents, with two differences:

- NIS2 has no consolidated text in Spanish. Its Articles and Annexes come from the Official Journal, `32022L2555`. The corrections to NIS2 do not concern the Spanish edition.
- The Spanish editions have their own corrections: the GDPR in 2018 and 2021, and the AI Act in 2025 and 2026. The consolidated texts include them, and `fetch_regulations.py` applies those that change a Recital.

About all the texts:

- Consolidated texts include later amendments and corrections. They are documentation without legal effect: only the Official Journal is authentic.
- Consolidated texts leave out the Recitals, so those come from the Official Journal. The 2018 correction to GDPR Recital 71 is applied by `fetch_regulations.py`. The AI Act Recitals are the original ones from 2024, and the Recitals of the amending Regulation are not included.
- NIS2 is a directive. The national laws that implement it are not included.

`documents/en/` and `documents/es/` hold the texts, split into Articles, Recitals and Annexes, with the source address and checksum of each download. To update a text, change its version in `regulations.py`, then run:

```bash
pip install -r requirements-dev.txt
python fetch_regulations.py
```

The app does not detect new amendments by itself.

## Saved search index

The embeddings are saved in `.index/`, one file per regulation and language, which is not committed to Git. A later start reads those files instead of paying OpenAI to embed the texts again. A regulation is embedded again only when its text chunks or the embedding model change. A missing or damaged file is rebuilt automatically.

`python build_index.py` creates the files ahead of time. Embedding all four regulations in both languages takes about 940,000 tokens (estimated at four characters per token), or about $0.02 at $0.02 per million tokens.

## Technology

- Python
- Streamlit
- OpenAI Responses API
- OpenAI Embeddings API (`text-embedding-3-small`)
- lxml for extracting the official texts (development only)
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

## Check the search with real questions

`check_search.py` asks 20 questions in everyday words, ten per language, and checks that the search finds the Articles that answer them. It uses the real OpenAI API, so it needs a key and costs a little. Run it after changing the search, its instructions or the model:

```bash
python check_search.py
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

The build command creates the search indexes because Render's default filesystem is ephemeral: a file that the running app writes is lost when the service restarts or, on the free plan, spins down. Files created by the build are part of the deployed app, so every start finds them. This needs no persistent disk, which the free plan does not offer. Each deploy may embed the regulations once. If the build cannot create the indexes, the deploy fails and the previous version keeps running.

With the old build command the app still works, but it embeds all the regulations again after each restart, which makes the first page load slower.

Never commit a real API key to GitHub.

## Usage limits

The app has no login, so these limits restrict how much visitors can spend on OpenAI. Each one is an optional environment variable, read when the app starts:

| Variable | Default | What it limits |
| --- | --- | --- |
| `MAX_QUESTIONS_PER_SESSION` | 10 | Questions per browser session |
| `MAX_QUESTIONS_PER_DAY` | 100 | Questions per day from all visitors together, reset at midnight UTC |
| `MAX_QUESTION_CHARS` | 500 | Characters in one question |
| `MAX_OUTPUT_TOKENS` | 4000 | Tokens OpenAI may generate per answer, including reasoning tokens |

The step that picks the Articles is a separate, small request to the same model, with its own limit of 4,000 tokens. It is repeated once if it picks nothing.

Setting either question limit to `0` stops all questions. An invalid value falls back to the default. A question counts as soon as it is accepted, even if the answer then fails.

What these limits do not protect against:

- **Restarts.** The counters are in memory, so a restart, redeploy, or Render spin-down resets the daily count.
- **Several instances.** Each running instance has its own daily count.
- **New sessions.** Reloading the page starts a new session. Only the daily limit applies across sessions.
- **One visitor using up the day.** Visitors are not identified, so one person can use the whole daily limit.
- **Indexing.** Without indexes from the build, the app embeds the regulations after each restart, and again on page loads while indexing keeps failing. These calls are not counted.
- **Other uses of the API key.** Only questions asked in this app are counted.

For a cap that survives all of these, set a [hard spend limit](https://developers.openai.com/api/docs/guides/spend-limits) in your OpenAI account. A spend alert only notifies you and does not stop requests.

## Run the tests

The tests use a fake OpenAI client, so they need no API key and cost nothing:

```bash
pip install -r requirements.txt pytest
python -m pytest
```

## Roadmap

1. Compare how several regulations treat the same event, such as incident notification.
2. Measure answer quality with a set of checked questions.
3. Add security controls and deployment hardening.

## Important notice

This project is an educational proof of concept. Its outputs are informational and do not constitute legal advice or a formal compliance assessment. It uses the texts listed under [Official sources](#official-sources). Do not rely on the assistant as a substitute for checking the official text.
