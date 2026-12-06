"""Citations: each claim of an answer resolved to the exact evidence entries it cites, and printed.

A Citation keeps a copy of the MediaRef as the row holds it, so the history, --show and --save all
work from the same record, and --save files copies that okf-ground already passes on the row.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass

from kdbagent.library import Library, refs_of


@dataclass
class Citation:
    n: int  # its number in the printed answer, from 1
    claim: int  # the claim it supports, from 0
    object: str  # the row's IRI
    table: str
    index: int  # the entry of the row's evidence
    ref: dict  # the MediaRef as the row holds it
    paper: str  # such as 2406.09246

    @property
    def page(self) -> int | None:
        return self.ref.get("page")

    @property
    def text(self) -> str:
        return str(self.ref.get("quote") or self.ref.get("value") or self.ref.get("cell") or "")

    def to_dict(self) -> dict:
        return asdict(self)


def resolve(answer, lib: Library) -> list[Citation]:
    """The citations of an answer, one per claim and entry, numbered in order of first use. The same
    passage keeps one number, even when two rows cite it (a model and its training link often do)."""
    out: list[Citation] = []
    number: dict[str, int] = {}
    for c_no, claim in enumerate(answer.claims):
        table, row = lib.rows[claim.object]
        refs = refs_of(row.get("evidence"))
        for i in claim.evidence:
            key = json.dumps(refs[i], sort_keys=True)
            number.setdefault(key, len(number) + 1)
            if not any(c.n == number[key] and c.claim == c_no for c in out):
                out.append(Citation(number[key], c_no, claim.object, table, i, dict(refs[i]),
                                    lib.paper(refs[i].get("sha256"))))
    return out


def numbers(cites: list[Citation], claim: int) -> list[int]:
    return sorted({c.n for c in cites if c.claim == claim})


def render(question: str, answer, cites: list[Citation], footer: str = "") -> str:
    """The answer as a person reads it: one line per claim with its citation numbers, then the sources."""
    lines = [f"Q: {question}", ""]
    if not answer.answerable:
        lines.append("The lake does not contain the answer.")
        if answer.note:
            lines.append(f"Missing: {answer.note}")
    else:
        for i, claim in enumerate(answer.claims):
            marks = "".join(f"[{n}]" for n in numbers(cites, i))
            lines.append(f"{claim.text} {marks}")
        if answer.note:
            lines += ["", f"Note: {answer.note}"]
    first = {}
    for c in cites:
        first.setdefault(c.n, c)
    if first:
        lines += ["", "Sources"]
        for n, c in sorted(first.items()):
            kind = "quote" if c.ref.get("quote") else "value" if c.ref.get("value") else "cell"
            lines.append(f"[{n}] arXiv {c.paper}, page {c.page}, {kind}: \"{c.text}\"")
            lines.append(f"     {c.object}#evidence/{c.index}")
    if footer:
        lines += ["", footer]
    return "\n".join(lines)
