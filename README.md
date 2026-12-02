# TruthLens

TruthLens extracts factual claims from text and checks them against retrieved sources. Each claim gets a verdict and, when available, an excerpt you can check against its source. The report also shows cited event and publication dates.

## Run locally

Use Python 3.11 or newer. From the project folder in PowerShell:

~~~powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
~~~

Click **Run sample case** to try the app with a fictional recruitment notice. The sample runs without an API key.

For your own text, copy `.env.example` to `.env` and set `GEMINI_API_KEY`. Paste the text, optionally add source URLs, and click **Run investigation**. If you leave the URLs blank, the app looks up eligible public claims on English Wikipedia. For recruitment claims, supply the official job posting or notice.

## How it works

LangGraph runs four steps: extract claims, retrieve passages, assess the evidence, and build the report. Gemini selects numbered excerpts from retrieved text. TruthLens uses those IDs to quote the original text and assign a verdict: **Supported**, **Contradicted**, **Conflicting evidence**, or **Insufficient evidence**. Expand **Review retrieved evidence** to inspect passages that were considered.

You can save a case to SQLite by opting in. Live mode sends submitted text and relevant excerpts to Gemini. Automatic lookup sends search terms to Wikipedia. Remove personal details before submitting.

## Checks and limits

Fixture checks passed for **33 synthetic cases and 37 labeled claims**. The fixture runner uses deterministic inputs and rules. A live Gemini benchmark is available but has yet to be run.

~~~powershell
python evaluate.py fixtures
python -m unittest discover -s tests -v
~~~

Retrieval covers public HTML and plain-text pages. Login screens, PDFs, and pages that require JavaScript rendering may provide no usable evidence. Check the cited source before relying on a verdict.
