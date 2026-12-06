"""The question history: a SQLite file next to the kDB, history.sqlite beside kdb.toml.

Each question keeps its answer, its citations (copies of the MediaRefs it cited), the model, the
token counts, and the version of the kDB it read: the git commit of the kDB folder (and whether it
had uncommitted changes) and the lake snapshot. A saved answer records the IRI of its analyses row.
"""

from __future__ import annotations

import json
import sqlite3
import subprocess
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS questions(
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    asked_at TEXT NOT NULL,
    question TEXT NOT NULL,
    answerable INTEGER NOT NULL,
    answer TEXT NOT NULL,          -- the answer as printed, with citation numbers
    note TEXT,
    claims JSON NOT NULL,          -- [{text, object, evidence}]
    model TEXT,
    kdb_commit TEXT,
    kdb_dirty INTEGER,
    lake_snapshot INTEGER,
    input_tokens INTEGER,
    output_tokens INTEGER,
    requests INTEGER,
    saved_iri TEXT                 -- the analyses row, once saved
);
CREATE TABLE IF NOT EXISTS citations(
    question_id INTEGER NOT NULL REFERENCES questions(id),
    n INTEGER NOT NULL,            -- the number printed in the answer
    claim INTEGER NOT NULL,
    object TEXT NOT NULL,          -- the row
    tbl TEXT NOT NULL,
    evidence_index INTEGER NOT NULL,
    paper TEXT,
    page INTEGER,
    quote TEXT,
    value TEXT,
    ref JSON NOT NULL              -- the MediaRef as the row held it
);
"""


@dataclass
class Version:
    commit: str | None
    dirty: bool | None
    snapshot: int | None

    def __str__(self) -> str:
        commit = (self.commit or "no git")[:10] + (" (uncommitted changes)" if self.dirty else "")
        return f"lake snapshot {self.snapshot}, kDB commit {commit}"


def kdb_version(root: Path, snapshot: int | None) -> Version:
    """The git commit of the kDB folder and the lake snapshot an answer read."""
    def git(*args) -> str | None:
        try:
            out = subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True, timeout=10)
        except (OSError, subprocess.SubprocessError):
            return None
        return out.stdout.strip() if out.returncode == 0 else None

    commit = git("rev-parse", "HEAD")
    status = git("status", "--porcelain", "--", ".") if commit else None
    return Version(commit, bool(status) if status is not None else None, snapshot)


def path_for(toml: Path) -> Path:
    return Path(toml).absolute().parent / "history.sqlite"


class History:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.db = sqlite3.connect(self.path)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)

    def close(self) -> None:
        self.db.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def add(self, question: str, answer, printed: str, cites, model: str | None, version: Version,
            usage: dict | None = None) -> int:
        usage = usage or {}
        with self.db:
            cur = self.db.execute(
                "INSERT INTO questions(asked_at, question, answerable, answer, note, claims, model, kdb_commit, kdb_dirty,"
                " lake_snapshot, input_tokens, output_tokens, requests) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (datetime.now(timezone.utc).isoformat(timespec="seconds"), question, int(answer.answerable), printed,
                 answer.note, json.dumps([c.model_dump() for c in answer.claims]), model, version.commit,
                 None if version.dirty is None else int(version.dirty), version.snapshot,
                 usage.get("input_tokens"), usage.get("output_tokens"), usage.get("requests")))
            qid = cur.lastrowid
            self.db.executemany(
                "INSERT INTO citations VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                [(qid, c.n, c.claim, c.object, c.table, c.index, c.paper, c.page, c.ref.get("quote"), c.ref.get("value"),
                  json.dumps(c.ref)) for c in cites])
        return qid

    def mark_saved(self, qid: int, iri: str) -> None:
        with self.db:
            self.db.execute("UPDATE questions SET saved_iri = ? WHERE id = ?", (iri, qid))

    def recent(self, limit: int = 20) -> list[sqlite3.Row]:
        return self.db.execute("SELECT * FROM questions ORDER BY id DESC LIMIT ?", (limit,)).fetchall()

    def get(self, qid: int) -> sqlite3.Row | None:
        return self.db.execute("SELECT * FROM questions WHERE id = ?", (qid,)).fetchone()

    def citations(self, qid: int) -> list[sqlite3.Row]:
        return self.db.execute("SELECT * FROM citations WHERE question_id = ? ORDER BY n, claim", (qid,)).fetchall()


def listing(rows) -> str:
    """kdb history: one line per question, newest first."""
    if not rows:
        return "no questions yet; ask one with kdb ask \"<question>\""
    lines = [f"{'id':>4}  {'asked (UTC)':<20} {'snapshot':>8}  {'commit':<8} {'claims':>6}  question"]
    for r in rows:
        mark = "refused" if not r["answerable"] else f"{len(json.loads(r['claims'])):>2} cl."
        saved = "  [saved]" if r["saved_iri"] else ""
        lines.append(f"{r['id']:>4}  {r['asked_at'][:19].replace('T', ' '):<20} {r['lake_snapshot'] or '-':>8}  "
                     f"{(r['kdb_commit'] or '-')[:7]:<8} {mark:>6}  {r['question']}{saved}")
    return "\n".join(lines)


def detail(row, cites) -> str:
    """kdb history <id>: the answer as it was printed, then its version and usage."""
    dirty = " (uncommitted changes)" if row["kdb_dirty"] else ""
    tokens = (f"{row['input_tokens']} in / {row['output_tokens']} out, {row['requests']} requests"
              if row["input_tokens"] is not None else "not recorded")
    lines = [f"#{row['id']} asked {row['asked_at']} with {row['model']}", row["answer"], "",
             f"kDB commit {row['kdb_commit'] or '-'}{dirty}, lake snapshot {row['lake_snapshot']}", f"tokens: {tokens}"]
    if row["saved_iri"]:
        lines.append(f"saved as {row['saved_iri']}")
    return "\n".join(lines)


def stored_citations(rows) -> list:
    """The Citation records of a stored question, for --show and --save of an earlier answer."""
    from kdbagent.citations import Citation

    return [Citation(r["n"], r["claim"], r["object"], r["tbl"], r["evidence_index"], json.loads(r["ref"]), r["paper"])
            for r in rows]
