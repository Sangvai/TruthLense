from dataclasses import dataclass, field
from enum import StrEnum


class Verdict(StrEnum):
    SUPPORTED = "Supported"
    CONTRADICTED = "Contradicted"
    CONFLICTING = "Conflicting evidence"
    INSUFFICIENT = "Insufficient evidence"


class Relation(StrEnum):
    SUPPORT = "support"
    CONTRADICT = "contradict"
    CONTEXT = "context"


@dataclass(frozen=True)
class Scope:
    company: str
    role: str
    location: str
    cycle: str


@dataclass(frozen=True)
class Claim:
    id: str
    original: str
    statement: str
    kind: str
    scope: Scope
    value: str


@dataclass(frozen=True)
class Passage:
    id: str
    title: str
    url: str
    text: str
    published: str | None
    publisher: str
    origin: str = ""
    authority: str = "unclear"


@dataclass(frozen=True)
class Judgment:
    passage_id: str
    excerpt: str
    relation: Relation
    scope: Scope
    authority: str
    original_passage_id: str
    event_date: str | None


@dataclass(frozen=True)
class Citation:
    passage_id: str
    title: str
    url: str
    excerpt: str
    published: str | None
    relation: Relation
    authority: str
    origin: str
    event_date: str | None


@dataclass(frozen=True)
class Finding:
    claim: Claim
    verdict: Verdict
    reason: str
    strength: str
    citations: list[Citation]


@dataclass(frozen=True)
class TimelineEntry:
    date: str | None
    date_type: str
    description: str
    passage_id: str
    url: str


@dataclass(frozen=True)
class Report:
    mode: str
    findings: list[Finding]
    timeline: list[TimelineEntry]
    source_count: int
    messages: list[str]
    reviewed_passages: list[Passage] = field(default_factory=list)
