import re
from calendar import month_abbr, month_name
from dataclasses import astuple
from datetime import date

from .domain import Citation, Claim, Finding, Judgment, Passage, Relation, Verdict


def normalize(value: str) -> str:
    return " ".join(value.casefold().split())


def valid_date(value: str | None) -> str | None:
    try:
        parsed = date.fromisoformat(value or "")
    except ValueError:
        return None
    return value if parsed.isoformat() == value else None


def same_scope(claim: Claim, judgment: Judgment) -> bool:
    if claim.kind == "other" and not claim.scope.role:
        # Public facts have no recruitment role. The source assessment
        # checks event identity without treating a country as an employer.
        return True
    expected = tuple(map(normalize, astuple(claim.scope)))
    actual = tuple(map(normalize, astuple(judgment.scope)))
    if any(left and left != right for left, right in zip(expected, actual)):
        return False
    if claim.kind != "other" and not all(expected[:2]):
        return False
    if judgment.relation == Relation.CONTRADICT and (
        claim.kind != "other" or any(expected)
    ):
        # When recruiting scope is incomplete, alternate values may describe
        # a different opening. Generic claims use the semantic assessment.
        return all(expected)
    return True


def grounded_excerpt(excerpt: str, passage: Passage | None) -> bool:
    return bool(passage and excerpt.strip() and excerpt in passage.text)


def grounded_event_date(value: str | None, excerpt: str) -> str | None:
    if not valid_date(value):
        return None
    day = date.fromisoformat(value)
    if re.search(rf"(?<!\d){value}(?!\d)", excerpt):
        return value
    months = "|".join((month_name[day.month], month_abbr[day.month]))
    day_first = rf"0?{day.day}(?:st|nd|rd|th)?\s+(?:{months})\.?,?\s+{day.year}"
    month_first = rf"(?:{months})\.?\s+0?{day.day}(?:st|nd|rd|th)?,?\s+{day.year}"
    if re.search(rf"\b(?:{day_first}|{month_first})\b", excerpt, re.IGNORECASE):
        return value
    return None


def verify(claim: Claim, passages: list[Passage], judgments: list[Judgment]) -> Finding:
    lookup = {passage.id: passage for passage in passages}
    accepted = []
    for judgment in judgments:
        passage = lookup.get(judgment.passage_id)
        if not grounded_excerpt(judgment.excerpt, passage):
            continue
        if judgment.relation != Relation.CONTEXT and not same_scope(claim, judgment):
            continue
        accepted.append((judgment, passage))

    # Union mirrors transitively. Publishers are conservatively merged because
    # multiple pages from one publisher are not independent corroboration.
    parent = {passage.id: passage.id for passage in passages}
    groups: dict[str, str] = {}

    def root(key: str) -> str:
        while parent[key] != key:
            key = parent[key]
        return key

    def merge(left: str, right: str) -> None:
        parent[root(left)] = root(right)

    for judgment, passage in accepted:
        if judgment.original_passage_id in lookup:
            merge(passage.id, judgment.original_passage_id)
        for key in (
            f"publisher:{passage.publisher}",
            f"notice:{passage.origin}" if passage.origin else "",
            f"wording:{normalize(judgment.excerpt)}",
            f"passage:{normalize(passage.text)}",
        ):
            if key:
                merge(passage.id, groups.setdefault(key, passage.id))

    citations: list[Citation] = []
    seen: set[tuple[str, Relation, str]] = set()
    for judgment, passage in accepted:
        group = root(passage.id)
        if passage.origin or passage.authority != "unclear":
            authority = passage.authority
        elif judgment.authority == "first-party" and passage.authority == "unclear":
            authority = "reported first-party"
        else:
            authority = judgment.authority
        key = (group, judgment.relation, passage.id)
        if key in seen:
            continue
        seen.add(key)
        citations.append(Citation(
            passage.id, passage.title, passage.url, judgment.excerpt,
            passage.published, judgment.relation, authority, group,
            grounded_event_date(judgment.event_date, judgment.excerpt),
        ))

    support = {c.origin for c in citations if c.relation == Relation.SUPPORT}
    contradict = {c.origin for c in citations if c.relation == Relation.CONTRADICT}
    if any(left != right for left in support for right in contradict):
        verdict = Verdict.CONFLICTING
        reason = "Separate source groups give incompatible accounts of this claim."
    elif support and contradict:
        verdict = Verdict.INSUFFICIENT
        reason = "The underlying source gives inconsistent information about this claim."
    elif support:
        verdict = Verdict.SUPPORTED
        reason = "A retrieved passage directly supports this claim in the relevant context."
    elif contradict:
        verdict = Verdict.CONTRADICTED
        reason = "A retrieved passage explicitly gives an incompatible fact for the same context."
    else:
        verdict = Verdict.INSUFFICIENT
        if not passages:
            reason = "No source passages were retrieved for this claim."
        elif not judgments:
            reason = "No retrieved passage was selected as evidence for this claim."
        elif not accepted:
            reason = "The proposed citations did not match the retrieved text or claim scope."
        else:
            reason = "The selected passages provide context but do not establish or disprove this claim."

    decisive = [c for c in citations if c.relation != Relation.CONTEXT]
    strength = "Relevant direct evidence is missing."
    if decisive:
        origin_count = len(support | contradict)
        primary = any(c.authority == "first-party" for c in decisive)
        reported = any(c.authority == "reported first-party" for c in decisive)
        authority_text = "Includes a first-party notice." if primary else (
            "A page appears to be first-party, but publisher identity is unconfirmed."
            if reported else "Decisive passages have secondary or unclear authority."
        )
        independence = (
            "The decisive passages trace to one source group."
            if origin_count == 1 else
            f"The decisive passages trace to {origin_count} source groups."
        )
        strength = f"The passages address the claim directly. {authority_text} {independence}"
    return Finding(claim, verdict, reason, strength, citations)
