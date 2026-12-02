import os
import sqlite3
from collections import Counter
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import streamlit as st

from truthlens.domain import Relation, Report, Verdict
from truthlens.fixtures import assess_sample, cases, extract_sample, sample_passages
from truthlens.retrieval import checked_url, collect_live
from truthlens.storage import list_cases, load_case, save_case
from truthlens.workflow import build_graph

ROOT = Path(__file__).resolve().parent
ENV_FILE = ROOT / ".env"
if ENV_FILE.is_file():
    from dotenv import load_dotenv

    load_dotenv(ENV_FILE)
DB = Path(os.getenv("TRUTHLENS_DB_PATH") or ROOT / "data" / "truthlens.sqlite3")
MAX_TEXT = 12000
STEPS = {
    "extract_claims": "Extracting claims",
    "collect_evidence": "Retrieving source passages",
    "verify_claims": "Checking claims and citations",
    "assemble_report": "Building the report",
}
RELATIONS = {
    Relation.SUPPORT: "Supports the claim",
    Relation.CONTRADICT: "Contradicts the claim",
    Relation.CONTEXT: "Context only",
}

st.set_page_config(page_title="TruthLens", page_icon="🔎", layout="wide")


def sample_configuration():
    case = cases()[0]
    passages = sample_passages(case)
    return case["message"], build_graph(extract_sample, lambda _: (passages, []), assess_sample)


def live_configuration(text: str, urls: list[str]):
    from truthlens.model import InvestigatorModel

    model = InvestigatorModel()

    def collect(claims):
        return collect_live(urls, claims)

    return text, build_graph(model.extract, collect, model.assess)


def run(text: str, urls: list[str], sample: bool, keep: bool) -> None:
    if not sample and not text.strip():
        st.warning("Paste a message, post, or article to start an investigation.")
        return
    if not sample and not os.getenv("GEMINI_API_KEY", "").strip():
        st.error("Live investigations need a Gemini API key. Set GEMINI_API_KEY or run the sample case.")
        return

    st.session_state.pop("report", None)
    st.session_state.pop("saved_id", None)
    mode = "sample" if sample else "live"
    status = st.status(STEPS["extract_claims"], expanded=True)
    try:
        input_text, graph = sample_configuration() if sample else live_configuration(
            text.strip(), urls,
        )
        labels = list(STEPS.values())
        for index, update in enumerate(graph.stream({"text": input_text, "mode": mode}, stream_mode="updates")):
            status.write(f"✓ {labels[index]}")
            if index + 1 < len(labels):
                status.update(label=labels[index + 1])
            if "assemble_report" in update:
                st.session_state.report = update["assemble_report"]["report"]
    except (RuntimeError, ImportError) as exc:
        status.update(label="Investigation unavailable", state="error", expanded=False)
        st.error(str(exc))
        return
    status.update(label="Investigation complete", state="complete", expanded=False)
    if keep:
        try:
            st.session_state.saved_id = save_case(DB, st.session_state.report)
        except (sqlite3.Error, OSError):
            st.warning("The investigation finished, but the case could not be saved.")


def saved_case_picker():
    with st.sidebar:
        st.subheader("Saved investigations")
        try:
            items = list_cases(DB)
        except (sqlite3.Error, OSError):
            st.warning("Saved cases are temporarily unavailable.")
            return
        if not items:
            st.caption("Save a completed case to reopen it here.")
            return

        def display(item):
            case_id, saved_at, mode = item
            try:
                timestamp = datetime.fromisoformat(saved_at).astimezone(ZoneInfo("Asia/Kolkata"))
                date_label = timestamp.strftime("%d %b %Y, %I:%M %p IST")
            except (ValueError, KeyError):
                date_label = saved_at
            return f"Case {case_id} · {mode.title()} · {date_label}"

        selection = st.selectbox("Choose a case", items, format_func=display)
        if st.button("Open case", width="stretch"):
            try:
                report = load_case(DB, selection[0])
            except (sqlite3.Error, OSError):
                st.warning("This case could not be reopened.")
                return
            if report:
                st.session_state.report = report
                st.session_state.saved_id = selection[0]


def show_report(report: Report) -> None:
    st.header("Investigation report", divider="blue")
    is_sample = report.mode == "sample"
    if is_sample:
        st.info("Sample evidence · The recruitment message, employers and source notices are fictional.")
        with st.expander("Read the sample message"):
            st.text(cases()[0]["message"])
    else:
        st.caption("Live evidence · Based on the public passages retrieved for this run.")
    if "saved_id" in st.session_state:
        st.caption(f"Saved case {st.session_state.saved_id}")
    for message in report.messages:
        st.warning(message)
    if not report.findings:
        return

    counts = Counter(row.verdict for row in report.findings)
    st.subheader("Case summary")
    st.caption(
        f"{len(report.findings)} claims evaluated · {report.source_count} source pages retrieved"
    )
    for column, verdict in zip(st.columns(4), Verdict):
        column.metric(verdict.value, counts[verdict])

    st.subheader("Claim findings")
    st.dataframe(
        [{"Claim": row.claim.id, "Statement": row.claim.statement, "Verdict": row.verdict.value}
         for row in report.findings],
        hide_index=True, width="stretch",
    )
    for row in report.findings:
        with st.expander(f"{row.claim.id} · {row.verdict.value}"):
            st.caption("Original wording")
            st.text(row.claim.original)
            scope = row.claim.scope
            scope_values = (scope.company, scope.role, scope.location, scope.cycle)
            if any(scope_values):
                st.text(" · ".join(value for value in scope_values if value))
            st.write(row.reason)
            st.caption(row.strength)
            if not row.citations:
                st.caption("No citation was attached to this claim.")
            for citation in row.citations:
                with st.container(border=True):
                    st.text(f"{citation.passage_id} · {citation.title}")
                    st.caption(
                        f"{RELATIONS[citation.relation]} · {citation.authority.title()} · "
                        f"Published {citation.published or 'date unknown'} · Source group {citation.origin}"
                    )
                    st.text(citation.excerpt)
                    if is_sample:
                        st.text(citation.url)
                    else:
                        try:
                            source_url, _, _ = checked_url(citation.url)
                        except ValueError:
                            continue
                        st.link_button(f"Open source {row.claim.id} · {citation.passage_id}", source_url)

    if report.reviewed_passages:
        with st.expander("Review retrieved evidence"):
            st.caption("Passages submitted for assessment. Use the claim findings above to see accepted citations.")
            for passage in report.reviewed_passages:
                st.text(f"{passage.id} · {passage.title}")
                st.text(passage.text)
                try:
                    source_url, _, _ = checked_url(passage.url)
                except ValueError:
                    continue
                st.link_button(f"Open retrieved source {passage.id}", source_url)

    st.subheader("Timeline")
    if report.timeline:
        st.dataframe(
            [{"Date": entry.date or "Unknown", "Date type": entry.date_type,
              "Description": entry.description, "Evidence": entry.passage_id}
             for entry in report.timeline],
            hide_index=True, width="stretch",
        )
    else:
        st.caption("No event or publication dates could be established.")


st.title("TruthLens")
st.markdown("Investigate claims in recruitment messages, public posts, and articles.")
with st.container(border=True):
    text = st.text_area("Message, post, or article", max_chars=MAX_TEXT, height=195,
                        placeholder="Paste the text you want to investigate…")
    with st.expander("Source options"):
        url_text = st.text_area(
            "Public source URLs", max_chars=12000, height=90,
            placeholder="One public URL per line",
            help="Optional for public facts. For recruitment, add the official job posting or hiring notice.",
        )
        st.caption("Without a URL, TruthLens looks up public factual claims on English Wikipedia.")
    keep = st.checkbox("Save this case locally", value=False)
    st.caption(
        "Live mode sends submitted text and relevant passages to Gemini. "
        "Automatic lookup sends search terms to Wikipedia. "
        "Remove personal details before running an investigation."
    )
    actions = st.columns([1, 1, 3])
    run_live = actions[0].button("Run investigation", type="primary")
    run_sample = actions[1].button("Run sample case")
    if run_live or run_sample:
        urls = [line.strip() for line in url_text.splitlines() if line.strip()]
        run(text, urls, run_sample, keep)

saved_case_picker()
if "report" in st.session_state:
    show_report(st.session_state.report)
