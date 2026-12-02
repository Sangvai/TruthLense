from collections.abc import Callable
from typing import TypedDict

from .domain import Claim, Finding, Judgment, Passage, Relation, Report, TimelineEntry
from .verification import valid_date, verify


class InvestigationState(TypedDict, total=False):
    text: str
    mode: str
    claims: list[Claim]
    passages: list[Passage]
    findings: list[Finding]
    messages: list[str]
    report: Report


Extract = Callable[[str], list[Claim]]
Collect = Callable[[list[Claim]], tuple[list[Passage], list[str]]]
Assess = Callable[[Claim, list[Passage]], list[Judgment]]


def extract_claims(state: InvestigationState, extract: Extract) -> InvestigationState:
    claims = extract(state["text"])
    messages = [] if claims else ["No checkable claims were extracted from this text."]
    return {"claims": claims, "messages": messages}


def collect_evidence(state: InvestigationState, collect: Collect) -> InvestigationState:
    passages, messages = collect(state["claims"]) if state["claims"] else ([], [])
    return {"passages": passages, "messages": state["messages"] + messages}


def verify_claims(state: InvestigationState, assess: Assess) -> InvestigationState:
    passages = state["passages"]
    findings = [
        verify(claim, passages, assess(claim, passages) if passages else [])
        for claim in state["claims"]
    ]
    return {"findings": findings}


def assemble_report(state: InvestigationState) -> InvestigationState:
    timeline = {}
    for finding in state["findings"]:
        for citation in finding.citations:
            publication = TimelineEntry(
                valid_date(citation.published), "Publication", citation.title,
                citation.passage_id, citation.url,
            )
            timeline.setdefault((citation.url, "Publication"), publication)
            if citation.event_date and citation.relation != Relation.CONTEXT:
                event = TimelineEntry(
                    citation.event_date, "Event", finding.claim.kind.replace("_", " ").capitalize(),
                    citation.passage_id, citation.url,
                )
                timeline.setdefault((citation.url, "Event", citation.event_date, event.description), event)
    report = Report(
        state["mode"], state["findings"],
        sorted(timeline.values(), key=lambda entry: (entry.date is None, entry.date or "", entry.date_type)),
        len({passage.url for passage in state["passages"]}), state["messages"],
        state["passages"] if state["mode"] == "live" else [],
    )
    return {"report": report}


def investigation_nodes(extract: Extract, collect: Collect, assess: Assess) -> dict:
    return {
        "extract_claims": lambda state: extract_claims(state, extract),
        "collect_evidence": lambda state: collect_evidence(state, collect),
        "verify_claims": lambda state: verify_claims(state, assess),
        "assemble_report": assemble_report,
    }


def build_graph(extract: Extract, collect: Collect, assess: Assess):
    from langgraph.graph import END, START, StateGraph

    graph = StateGraph(InvestigationState)
    nodes = investigation_nodes(extract, collect, assess)
    for name, action in nodes.items():
        graph.add_node(name, action)
    order = [START, *nodes, END]
    for before, after in zip(order, order[1:]):
        graph.add_edge(before, after)
    return graph.compile()
