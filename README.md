# TruthLens

TruthLens checks claims in recruitment messages, news posts, and other text. It shows a verdict for each claim alongside the source excerpt it used, so you can inspect the evidence yourself.

**[Open the Streamlit demo](https://truthlense-fjpr7lssskxthfhhydiqqv.streamlit.app)** · Click **Run sample case** to try it without an API key.

![TruthLens report showing the incorrect Titanic sinking date marked Contradicted and the cited event date of 15 April 1912](docs/truthlens-report.png)

## Example

Paste both claims into one investigation and add the [ICC match report](https://www.icc-cricket.com/tournaments/t20cricketworldcup/news/live-india-and-south-africa-face-off-in-t20-world-cup-final) under **Source options**.

| Claim | Expected verdict |
| --- | --- |
| India beat South Africa by **7 runs** in the 2024 Men’s T20 World Cup final. | Supported |
| India beat South Africa by **17 runs** in the 2024 Men’s T20 World Cup final. | Contradicted |

The ICC report records a seven-run win. Both claims can be checked against the same source.

## How it works

LangGraph runs four steps: it extracts individual claims, retrieves passages, assesses the evidence, and builds the report. Gemini selects excerpts by ID, and TruthLens displays the original text linked to those IDs. The report keeps event dates separate from publication dates when the source supplies them.

Each claim can be **Supported**, **Contradicted**, **Conflicting evidence**, or **Insufficient evidence**. Open **Review retrieved evidence** to see what the app considered, even when a verdict has no accepted citation. Cases can be saved to SQLite by opting in.

## Run locally

Use Python 3.11 or newer. From the project folder in PowerShell:

~~~powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
~~~

- **Run sample case** opens a fictional recruitment investigation without an API key.
- **Run investigation** checks your own text. Copy `.env.example` to `.env` and set `GEMINI_API_KEY`. Add public source URLs or leave them blank for an English Wikipedia lookup on public facts. For recruitment claims, use the official job posting or notice where available.

## Testing and limits

Deterministic fixture checks passed for **33 synthetic cases covering 37 labeled claims**. The live Gemini benchmark has no recorded results.

~~~powershell
python evaluate.py fixtures
python -m unittest discover -s tests -v
~~~

Live investigations send submitted text and relevant passages to Gemini. Automatic lookup sends search terms to Wikipedia. Remove personal details before submitting. Retrieval supports readable public HTML and plain text. Pages behind a login, PDFs, and sites that need JavaScript may yield insufficient evidence.
