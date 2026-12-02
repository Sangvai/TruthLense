import json
import re
from dataclasses import astuple
from pathlib import Path

from .domain import Claim, Judgment, Passage, Relation, Scope
from .verification import normalize, valid_date

DATA = Path(__file__).resolve().parent.parent / "fixtures"
CATEGORIES = {
    "job title": "title",
    "application deadline": "deadline",
    "hiring process": "process",
    "interview location": "interview_location",
    "application fee": "fee",
}
HEADER = re.compile(r"^(.+?) \| (.+?) \| (.+?) \| (.+?)$", re.MULTILINE)
NOTICE = re.compile(r"^([^:]+): (.+)$")


def cases() -> list[dict]:
    return json.loads((DATA / "cases.json").read_text(encoding="utf-8"))


def expected_answers() -> dict:
    return json.loads((DATA / "expected.json").read_text(encoding="utf-8"))


def extract_sample(text: str) -> list[Claim]:
    match = HEADER.search(text)
    if not match:
        return []
    scope = Scope(*match.groups())
    claims = []
    for line in text[match.end():].splitlines():
        entry = NOTICE.fullmatch(line)
        if entry and normalize(entry[1]) in CATEGORIES:
            claims.append(Claim(
                f"C{len(claims) + 1}", line, line, CATEGORIES[normalize(entry[1])],
                scope, entry[2],
            ))
    return claims


def sample_passages(case: dict) -> list[Passage]:
    return [Passage(**row) for row in case["passages"]]


def assess_sample(claim: Claim, passages: list[Passage]) -> list[Judgment]:
    judgments = []
    label = next((label for label, kind in CATEGORIES.items() if kind == claim.kind), "")
    if not label:
        return []
    expected_scope = tuple(map(normalize, astuple(claim.scope)))
    for passage in passages:
        header, _, detail = passage.text.partition("\n")
        match = HEADER.fullmatch(header)
        entry = NOTICE.fullmatch(detail)
        if not match or not entry:
            body = normalize(passage.text)
            if normalize(claim.scope.company) in body and (
                label in body or "no searchable listings" in body
            ):
                judgments.append(Judgment(
                    passage.id, passage.text, Relation.CONTEXT, Scope("", "", "", ""),
                    passage.authority, "", None,
                ))
            continue
        scope = Scope(*match.groups())
        # Scope labels are literal in the controlled fixtures.
        same_opening = tuple(map(normalize, astuple(scope))) == expected_scope
        if CATEGORIES.get(normalize(entry[1])) != claim.kind:
            if same_opening and len(passages) == 1:
                judgments.append(Judgment(
                    passage.id, passage.text, Relation.CONTEXT, scope, passage.authority, "", None,
                ))
            continue
        relation = Relation.CONTEXT
        if same_opening:
            relation = (
                Relation.SUPPORT if normalize(entry[2]) == normalize(claim.value)
                else Relation.CONTRADICT
            )
        event = valid_date(entry[2]) if claim.kind == "deadline" and same_opening else None
        judgments.append(Judgment(
            passage.id, passage.text, relation, scope, passage.authority, "", event,
        ))
    return judgments
