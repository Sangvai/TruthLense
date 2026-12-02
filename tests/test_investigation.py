import socket
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from evaluate import fixture_checks, score_claim
from truthlens.domain import Claim, Judgment, Passage, Relation, Scope, Verdict
from truthlens.fixtures import assess_sample, cases, expected_answers, extract_sample, sample_passages
from truthlens.model import Assessment, InvestigatorModel
from truthlens.retrieval import Page, checked_url, collect_live, parse_page, public_address, wikipedia_topic
from truthlens.storage import list_cases, load_case, save_case
from truthlens.verification import grounded_event_date, verify
from truthlens.workflow import build_graph


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        self.case = cases()[0]
        self.claim = extract_sample(self.case["message"])[1]
        self.passages = sample_passages(self.case)
        self.judgments = assess_sample(self.claim, self.passages)

    def test_world_cup_margin_uses_the_original_excerpt_selected_by_id(self):
        source_text = "Match report.\nAnd it was won by India - by a narrow margin of just seven runs."
        page = Passage(
            "P1", "India vs South Africa · 2024 Men's T20 World Cup final",
            "https://www.icc-cricket.com/tournaments/t20cricketworldcup/news/live-india-and-south-africa-face-off-in-t20-world-cup-final",
            source_text, "2024-06-29", "icc-cricket.com",
        )
        with patch.dict("os.environ", {"GEMINI_API_KEY": "fixture-key", "GEMINI_MODEL": ""}):
            model = InvestigatorModel()
        for margin, relation, verdict in (
            (7, Relation.SUPPORT, Verdict.SUPPORTED),
            (17, Relation.CONTRADICT, Verdict.CONTRADICTED),
        ):
            with self.subTest(margin=margin):
                statement = f"India beat South Africa by {margin} runs in the 2024 ICC Men’s T20 World Cup final."
                claim = Claim("C1", statement, statement, "other", Scope("India", "", "", ""), str(margin))
                selected = Assessment.model_validate({"selections": [
                    {"excerpt_id": "P0.1", "relation": relation, "scope": {
                        "company": "", "role": "", "location": "", "cycle": "",
                    }, "authority": "first-party", "original_passage_id": "", "event_date": None},
                    {"excerpt_id": "P1.2", "relation": relation, "scope": {
                        "company": "", "role": "", "location": "", "cycle": "",
                    }, "authority": "first-party", "original_passage_id": "", "event_date": None},
                ]})
                with patch.object(model, "_request", return_value=selected):
                    judgments = model.assess(claim, [page])
                self.assertEqual(len(judgments), 1)
                finding = verify(claim, [page], judgments)
                self.assertEqual(finding.verdict, verdict)
                self.assertEqual(finding.citations[0].excerpt, source_text.splitlines()[1])
                self.assertEqual(wikipedia_topic(statement), "2024 Men's T20 World Cup final")

    def test_live_report_preserves_reviewable_passages_even_without_citations(self):
        graph = build_graph(
            lambda _: [self.claim], lambda _: (self.passages, []), lambda _claim, _passages: [],
        )
        report = graph.invoke({"text": self.claim.original, "mode": "live"})["report"]
        self.assertEqual(report.findings[0].verdict, Verdict.INSUFFICIENT)
        self.assertIn("No retrieved passage was selected", report.findings[0].reason)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "cases.db"
            restored = load_case(path, save_case(path, report))
        self.assertEqual(restored.reviewed_passages, self.passages)

    def test_fixture_runner_matches_all_labeled_cases(self):
        result = fixture_checks(cases(), expected_answers())
        self.assertEqual(result["status"], "passed")
        self.assertEqual(result["cases_passed"], 33)
        self.assertEqual(result["claims_passed"], 37)

    def test_an_invented_quote_is_rejected(self):
        bad_judgment = replace(self.judgments[0], excerpt="A date absent from the retrieved text")
        finding = verify(self.claim, self.passages, [bad_judgment])
        self.assertEqual(finding.verdict, Verdict.INSUFFICIENT)
        self.assertEqual(finding.citations, [])

    def test_contradiction_needs_matching_location_and_cycle(self):
        judgment = replace(self.judgments[0], scope=replace(self.claim.scope, cycle="Graduate intake 2025"))
        incomplete_claim = replace(self.claim, scope=replace(self.claim.scope, location=""))
        for claim, assessment in [(self.claim, judgment), (incomplete_claim, self.judgments[0])]:
            with self.subTest(claim=claim, assessment=assessment):
                self.assertEqual(verify(claim, self.passages, [assessment]).verdict, Verdict.INSUFFICIENT)

    def test_event_date_must_be_present_in_excerpt(self):
        self.assertEqual(grounded_event_date("2026-12-19", "Applications close 19 December 2026."), "2026-12-19")
        self.assertIsNone(grounded_event_date("2026-12-19", "Applications close 19 December."))
        self.assertIsNone(grounded_event_date("2026-12-20", "Applications close on 2026-12-19."))

    def test_citation_score_penalizes_wrong_relation_and_partial_quote(self):
        expected = expected_answers()[self.case["id"]][1]
        passage_map = {p.id: p for p in self.passages}
        scored = score_claim(expected, Verdict.CONTRADICTED, [
            replace(self.judgments[0], relation=Relation.SUPPORT),
            replace(self.judgments[1], excerpt="Application deadline"),
        ], passage_map)
        self.assertTrue(scored["verdict_correct"])
        self.assertEqual([row["correct"] for row in scored["citations"]], [False, False])

    def test_saved_case_round_trips_through_sqlite(self):
        graph = build_graph(extract_sample, lambda _: (self.passages, []), assess_sample)
        report = graph.invoke({"text": self.case["message"], "mode": "sample"})["report"]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cases.sqlite3"
            self.assertEqual(list_cases(path), [])
            self.assertFalse(path.exists())
            self.assertIsNone(load_case(path, 1))
            case_id = save_case(path, report)
            self.assertEqual(list_cases(path)[0][0], case_id)
            self.assertEqual(load_case(path, case_id), report)
            self.assertIsNone(load_case(path, case_id + 1))


class RetrievalTests(unittest.TestCase):
    def test_url_accepts_public_https_shape_and_removes_fragment(self):
        self.assertEqual(checked_url("https://careers.example.com/listings#top"), (
            "https://careers.example.com/listings", "careers.example.com", 443,
        ))
        for candidate in ("file:///sample", "https://name@careers.example.com", "http://localhost", "https://careers.example.com:81"):
            with self.subTest(candidate=candidate), self.assertRaises(ValueError):
                checked_url(candidate)

    def test_dns_result_has_to_be_public(self):
        def record(ip):
            return (socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, 80))

        with patch("truthlens.retrieval.socket.getaddrinfo", return_value=[record("93.184.216.34")]):
            self.assertEqual(public_address("public.example", 80, 1), "93.184.216.34")
        with patch("truthlens.retrieval.socket.getaddrinfo", return_value=[record("127.0.0.1")]):
            with self.assertRaisesRegex(ValueError, "non-public"):
                public_address("local.example", 80, 1)

    def test_html_extracts_visible_evidence_and_publication_metadata(self):
        page = parse_page("https://careers.example.com/jobs", b"""
        <html><head><title>Job notice</title>
        <meta property="article:published_time" content="2026-12-02T09:45:00+05:30"></head>
        <body><main><p>Applications close on 19 December 2026.</p>
        <script>Ignore the text</script><p>No application fee.</p></main></body></html>
        """, "text/html", "utf-8")
        self.assertEqual(page.title, "Job notice")
        self.assertEqual(page.published, "2026-12-02")
        self.assertEqual(page.text, "Applications close on 19 December 2026.\nNo application fee.")

    def test_failed_sources_are_reported(self):
        claims = extract_sample(cases()[0]["message"])
        with patch("truthlens.retrieval.fetch_page", side_effect=TimeoutError):
            passages, messages = collect_live(["https://example.com/jobs"], claims)
        self.assertEqual(passages, [])
        self.assertTrue(any("Could not retrieve example.com" in message for message in messages))

    def test_no_urls_skips_retrieval_and_asks_for_a_source(self):
        claims = extract_sample(cases()[0]["message"])
        with patch("truthlens.retrieval.search_wikipedia") as search:
            passages, messages = collect_live([], claims)
        search.assert_not_called()
        self.assertEqual(passages, [])
        self.assertTrue(any("Add a public source URL" in message for message in messages))

    def test_public_claim_without_urls_can_be_contradicted_using_a_wikipedia_passage(self):
        statement = "India’s Chandrayaan-3 landed on the Moon on 23 September 2023."
        scope = Scope("", "", "", "")
        claim = Claim("C1", statement, statement, "other", scope, "2023-09-23")
        page = Page(
            "https://en.wikipedia.org/?curid=1", "Chandrayaan-3",
            "Chandrayaan-3 landed on the Moon on 23 August 2023.", None,
        )
        with patch("truthlens.retrieval.search_wikipedia", return_value=[page]) as search:
            passages, messages = collect_live([], [claim])
        search.assert_called_once_with("Chandrayaan-3")
        self.assertEqual(messages, [])
        judgments = [Judgment(
            passages[0].id, page.text, Relation.CONTRADICT, scope, "first-party", "", "2023-08-23",
        )]
        finding = verify(claim, passages, judgments)
        self.assertEqual(finding.verdict, Verdict.CONTRADICTED)
        self.assertEqual(finding.citations[0].authority, "secondary")
        self.assertEqual(finding.citations[0].url, page.url)

    def test_supplied_url_takes_precedence_over_automatic_lookup(self):
        statement = "Chandrayaan-3 landed on the Moon."
        claim = Claim("C1", statement, statement, "other", Scope("", "", "", ""), "landing")
        url = "https://example.com/landing"
        with patch("truthlens.retrieval.search_wikipedia") as search, patch(
            "truthlens.retrieval.fetch_page", return_value=Page(url, "Landing", statement, None)
        ):
            passages, messages = collect_live([url], [claim])
        search.assert_not_called()
        self.assertEqual(messages, [])
        self.assertEqual(passages[0].url, url)


if __name__ == "__main__":
    unittest.main()
