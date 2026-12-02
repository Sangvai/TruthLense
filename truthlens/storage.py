import json
import sqlite3
from contextlib import closing, contextmanager
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from .domain import Citation, Claim, Finding, Passage, Relation, Report, Scope, TimelineEntry, Verdict


SCHEMA = """
CREATE TABLE IF NOT EXISTS cases (
    id INTEGER PRIMARY KEY,
    saved_at TEXT NOT NULL,
    mode TEXT NOT NULL,
    source_count INTEGER NOT NULL,
    messages_json TEXT NOT NULL,
    timeline_json TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS claims (
    case_id INTEGER NOT NULL REFERENCES cases(id) ON DELETE CASCADE,
    position INTEGER NOT NULL,
    claim_json TEXT NOT NULL,
    verdict TEXT NOT NULL,
    reason TEXT NOT NULL,
    strength TEXT NOT NULL,
    PRIMARY KEY (case_id, position)
);
CREATE TABLE IF NOT EXISTS citations (
    case_id INTEGER NOT NULL,
    claim_position INTEGER NOT NULL,
    position INTEGER NOT NULL,
    citation_json TEXT NOT NULL,
    PRIMARY KEY (case_id, claim_position, position),
    FOREIGN KEY (case_id, claim_position)
        REFERENCES claims(case_id, position) ON DELETE CASCADE
);
CREATE TABLE IF NOT EXISTS reviewed_passages (
    case_id INTEGER NOT NULL REFERENCES cases(id) ON DELETE CASCADE,
    position INTEGER NOT NULL,
    passage_json TEXT NOT NULL,
    PRIMARY KEY (case_id, position)
);
"""


@contextmanager
def connect(path: Path):
    with closing(sqlite3.connect(path, timeout=5)) as connection:
        connection.execute("PRAGMA foreign_keys = ON")
        connection.row_factory = sqlite3.Row
        with connection:
            yield connection


def save_case(path: Path, report: Report) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    with connect(path) as db:
        db.executescript(SCHEMA)
        cursor = db.execute(
            "INSERT INTO cases (saved_at, mode, source_count, messages_json, timeline_json) "
            "VALUES (?, ?, ?, ?, ?)",
            (
                datetime.now(timezone.utc).isoformat(timespec="seconds"),
                report.mode, report.source_count, json.dumps(report.messages),
                json.dumps([asdict(row) for row in report.timeline]),
            ),
        )
        case_id = cursor.lastrowid
        db.executemany(
            "INSERT INTO reviewed_passages VALUES (?, ?, ?)",
            [(case_id, index, json.dumps(asdict(passage)))
             for index, passage in enumerate(report.reviewed_passages)],
        )
        for position, finding in enumerate(report.findings):
            db.execute(
                "INSERT INTO claims VALUES (?, ?, ?, ?, ?, ?)",
                (case_id, position, json.dumps(asdict(finding.claim)), finding.verdict,
                 finding.reason, finding.strength),
            )
            db.executemany(
                "INSERT INTO citations VALUES (?, ?, ?, ?)",
                [(case_id, position, index, json.dumps(asdict(citation)))
                 for index, citation in enumerate(finding.citations)],
            )
    return case_id


def list_cases(path: Path) -> list[tuple[int, str, str]]:
    if not path.is_file():
        return []
    with connect(path) as db:
        db.executescript(SCHEMA)
        rows = db.execute("SELECT id, saved_at, mode FROM cases ORDER BY id DESC").fetchall()
    return [tuple(row) for row in rows]


def load_case(path: Path, case_id: int) -> Report | None:
    if not path.is_file():
        return None
    with connect(path) as db:
        db.executescript(SCHEMA)
        case = db.execute("SELECT * FROM cases WHERE id = ?", (case_id,)).fetchone()
        if not case:
            return None
        rows = db.execute(
            "SELECT * FROM claims WHERE case_id = ? ORDER BY position", (case_id,),
        ).fetchall()
        references = db.execute(
            "SELECT * FROM citations WHERE case_id = ? ORDER BY claim_position, position", (case_id,),
        ).fetchall()
        reviewed = db.execute(
            "SELECT passage_json FROM reviewed_passages WHERE case_id = ? ORDER BY position",
            (case_id,),
        ).fetchall()
    by_claim: dict[int, list[Citation]] = {}
    for row in references:
        stored = json.loads(row["citation_json"])
        stored["relation"] = Relation(stored["relation"])
        by_claim.setdefault(row["claim_position"], []).append(Citation(**stored))
    findings = []
    for row in rows:
        claim = json.loads(row["claim_json"])
        claim["scope"] = Scope(**claim["scope"])
        findings.append(Finding(
            Claim(**claim), Verdict(row["verdict"]), row["reason"], row["strength"],
            by_claim.get(row["position"], []),
        ))
    return Report(
        case["mode"], findings,
        [TimelineEntry(**row) for row in json.loads(case["timeline_json"])],
        case["source_count"], json.loads(case["messages_json"]),
        [Passage(**json.loads(row["passage_json"])) for row in reviewed],
    )
