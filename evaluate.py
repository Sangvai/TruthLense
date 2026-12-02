import argparse
import json
import os
from dataclasses import asdict
from pathlib import Path
from tempfile import NamedTemporaryFile

from truthlens.domain import Relation, Verdict
from truthlens.fixtures import assess_sample, cases, expected_answers, extract_sample, sample_passages
from truthlens.verification import grounded_excerpt
from truthlens.workflow import build_graph

ROOT = Path(__file__).resolve().parent


def write_result(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as temp:
        temporary_path = Path(temp.name)
        json.dump(payload, temp, ensure_ascii=False, indent=2)
        temp.write("\n")
    temporary_path.replace(path)


def run_graph(case: dict, assess):
    # Both approaches get the same claims and identical retrieved passages.
    # The checked benchmark input is frozen so it isolates verification.
    claims = extract_sample(case["message"])
    passages = sample_passages(case)
    graph = build_graph(lambda _: claims, lambda _: (passages, []), assess)
    report = graph.invoke({"text": case["message"], "mode": "sample"})["report"]
    return claims, passages, report


def fixture_checks(dataset, gold):
    results = []
    for case in dataset:
        _, passages, report = run_graph(case, assess_sample)
        passage_map = {passage.id: passage for passage in passages}
        expected = {row["claim_id"]: row for row in gold[case["id"]]}
        got = {row.claim.id: row for row in report.findings}
        checks = []
        for claim_id, expected_row in expected.items():
            row = got.get(claim_id)
            citations = row.citations if row else []
            reference_ids = sorted(c.passage_id for c in citations if c.relation != Relation.CONTEXT)
            context_ids = sorted(c.passage_id for c in citations if c.relation == Relation.CONTEXT)
            originals_preserved = bool(row and row.claim.original in case["message"])
            group_count = len({c.origin for c in citations if c.relation != Relation.CONTEXT})
            excerpts_grounded = all(grounded_excerpt(c.excerpt, passage_map.get(c.passage_id)) for c in citations)
            observed = {
                "verdict": row.verdict if row else None,
                "references": reference_ids,
                "context_references": context_ids,
                "groups": group_count,
                "relations": {c.passage_id: c.relation for c in citations},
            }
            passed = originals_preserved and excerpts_grounded and all(
                observed[key] == expected_row[key] for key in observed
            )
            checks.append({
                "claim_id": claim_id, "passed": passed, "expected": expected_row,
                "observed": observed, "exact_excerpts": excerpts_grounded,
                "original_preserved": originals_preserved,
                "citations": [asdict(c) for c in citations],
            })
        results.append({
            "case_id": case["id"], "description": case["description"],
            "passed": got.keys() == expected.keys() and all(check["passed"] for check in checks),
            "checks": checks,
        })
    return {
        "mode": "deterministic fixture checks",
        "status": "passed" if all(result["passed"] for result in results) else "failed",
        "cases_passed": sum(result["passed"] for result in results), "case_count": len(results),
        "claims_passed": sum(check["passed"] for result in results for check in result["checks"]),
        "claim_count": sum(len(result["checks"]) for result in results),
        "results": results,
    }


def score_claim(expected, verdict, citations, passage_map, duplicate=False):
    decisive = set(expected["references"])
    actual_decisive = {
        citation.passage_id for citation in citations if citation.relation != Relation.CONTEXT
    }
    scored_citations = []
    for citation in citations:
        passage = passage_map.get(citation.passage_id)
        exact = grounded_excerpt(citation.excerpt, passage)
        correct_relation = expected["relations"].get(citation.passage_id) == citation.relation
        # Fixture notices put the asserted value and its qualifier on the
        # same line. Quoting just the field name is incomplete evidence.
        complete = bool(passage and (
            citation.relation == Relation.CONTEXT
            or passage.text.splitlines()[-1] in citation.excerpt
        ))
        scored_citations.append({
            "passage_id": citation.passage_id, "excerpt": citation.excerpt,
            "relation": citation.relation, "correct": exact and complete and correct_relation,
        })
    return {
        "verdict": verdict, "verdict_correct": verdict == expected["verdict"] and not duplicate,
        "duplicate_answer": duplicate,
        "exact_decisive_reference_set": decisive == actual_decisive,
        "citations": scored_citations,
    }


def metric(numerator: int, denominator: int) -> dict:
    return {
        "numerator": numerator, "denominator": denominator,
        "rate": round(numerator / denominator, 4) if denominator else None,
    }


def summarize(results: list[dict], approach: str) -> dict:
    claims = [claim for case in results if "claims" in case for claim in case["claims"]]
    insufficient = [row for row in claims if row["expected"]["verdict"] == Verdict.INSUFFICIENT]
    answered_insufficient = [row for row in claims if row[approach]["verdict"] == Verdict.INSUFFICIENT]
    citations = [c for row in claims for c in row[approach]["citations"]]
    return {
        "verdict_accuracy": metric(sum(row[approach]["verdict_correct"] for row in claims), len(claims)),
        "citation_correctness": metric(sum(c["correct"] for c in citations), len(citations)),
        "exact_decisive_reference_coverage": metric(
            sum(row[approach]["exact_decisive_reference_set"] for row in claims), len(claims),
        ),
        "insufficient_evidence_recall": metric(
            sum(row[approach]["verdict_correct"] for row in insufficient), len(insufficient),
        ),
        "insufficient_evidence_precision": metric(
            sum(row[approach]["verdict_correct"] for row in answered_insufficient),
            len(answered_insufficient),
        ),
    }


def live_benchmark(dataset: list[dict], gold: dict, output: Path) -> dict:
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
    if not os.getenv("GEMINI_API_KEY", "").strip():
        return {"mode": "live model benchmark", "status": "pending",
                "reason": "GEMINI_API_KEY is unavailable."}

    from truthlens.model import InvestigatorModel, ModelUnavailable

    model = InvestigatorModel(allow_fallback=False)
    results = []
    payload = {
        "mode": "live model benchmark on frozen synthetic passages",
        "model": model.name, "status": "running", "selected_cases": len(dataset), "results": results,
    }
    for case in dataset:
        try:
            claims, passages, report = run_graph(case, model.assess)
            baseline = model.baseline(claims, passages)
        except ModelUnavailable as exc:
            results.append({"case_id": case["id"], "error": str(exc)})
            write_result(output, payload)
            continue
        graph_rows = {row.claim.id: row for row in report.findings}
        baseline_rows = {row.claim_id: row for row in baseline}
        passage_map = {passage.id: passage for passage in passages}
        comparisons = []
        for expected in gold[case["id"]]:
            claim_id = expected["claim_id"]
            graph_row = graph_rows[claim_id]
            baseline_row = baseline_rows.get(claim_id)
            comparisons.append({
                "claim_id": claim_id, "claim": graph_row.claim.statement, "expected": expected,
                "langgraph": score_claim(expected, graph_row.verdict, graph_row.citations, passage_map),
                "single_call": score_claim(
                    expected, baseline_row.verdict if baseline_row else None,
                    baseline_row.citations if baseline_row else [], passage_map,
                    sum(row.claim_id == claim_id for row in baseline) > 1,
                ),
            })
        unexpected = sorted(set(baseline_rows) - set(graph_rows))
        results.append({"case_id": case["id"], "claims": comparisons, "unexpected_baseline_claim_ids": unexpected})
        print(f"Scored {case['id']}", flush=True)
        write_result(output, payload)

    paired = sum("claims" in row for row in results)
    payload.update(
        status="complete" if paired == len(dataset) else "partial" if paired else "failed",
        paired_cases=paired,
        metrics={name: summarize(results, name) for name in ("langgraph", "single_call")} if paired else {},
    )
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description="Run TruthLens fixture checks or a live model comparison.")
    parser.add_argument("mode", choices=("fixtures", "live"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--limit", type=int)
    options = parser.parse_args()
    if options.limit is not None and options.limit < 1:
        parser.error("--limit must be positive")
    default_name = "live-results.json" if options.mode == "live" else "fixture-results.json"
    output = options.output or ROOT / "evaluation" / default_name
    dataset = cases()[:options.limit]
    gold = expected_answers()
    payload = (
        fixture_checks(dataset, gold)
        if options.mode == "fixtures"
        else live_benchmark(dataset, gold, output)
    )
    if options.mode == "live" and payload["status"] == "pending" and options.output is None:
        output = ROOT / "evaluation" / "live-status.json"
    write_result(output, payload)
    print(json.dumps({key: value for key, value in payload.items() if key != "results"}, indent=2))
    print(f"Per-case output: {output}")
    return int(payload["status"] in {"failed", "partial"})


if __name__ == "__main__":
    raise SystemExit(main())
