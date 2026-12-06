"""ask --save: file an answer back into the lake as an analyses row that passes okf-validate and okf-ground.

The row holds the question, the answer as printed (each sentence followed by the numbers of its
citations), drew_on (the rows it cited, in order) and evidence: copies of the cited MediaRefs, in
citation order, so citation [n] is evidence entry n-1 of the analyses row. Each copy is the entry
okf-ground already passes on the row it came from, with the same page, bbox and highlight.

It is written with UpsertObjects, then checked with okf-validate and okf-ground on that row only.
If a check fails, the row is deleted again with DeleteObjects and the findings are raised, so a
failed save leaves no ungrounded row behind (the action log keeps both actions).
"""

from __future__ import annotations

import hashlib

from kdb_tools.actions import Context, Failed
from kdb_tools.actions.objects import DeleteObjects, UpsertObjects
from kdb_tools.tools import KdbTools

from kdbagent.citations import Citation, numbers
from kdbagent.write import slug

ANALYSIS = "https://kdb.aegean.ai/vla/classes/analysis"


def analysis_row(ctx: Context, question: str, claims: list[str], cites: list[Citation]) -> dict:
    """The analyses row for an answer. claims are the claim sentences, in order."""
    if not claims or not cites:
        raise Failed(["only an answer with cited claims can be saved; a refusal has no evidence to file"])
    first: dict[int, Citation] = {}
    for c in cites:
        first.setdefault(c.n, c)
    evidence = [first[n].ref for n in sorted(first)]
    text = " ".join(f"{t.strip()} " + "".join(f"[{n}]" for n in numbers(cites, i)) for i, t in enumerate(claims))
    digest = hashlib.sha256(f"{question}\n{text}".encode()).hexdigest()[:8]
    return {
        "iri": f"{ctx.iri_base.rstrip('/')}/analyses/{slug(question, 50)}-{digest}",
        "title": question if len(question) <= 120 else question[:117] + "...",
        "question": question,
        "answer": text,
        "drew_on": list(dict.fromkeys(c.object for c in cites)),
        "evidence": evidence,
    }


def save(ctx: Context, row: dict) -> tuple[str, list[str]]:
    """Write the row and check it; the IRI and any warnings. Raises Failed when it cannot be saved."""
    UpsertObjects().submit(ctx, {"class_iri": ANALYSIS, "rows": [row]})
    checked = KdbTools(ctx.root, ctx=ctx).check_pages([f"analyses/{row['iri']}"])
    if checked.errors:
        DeleteObjects().submit(ctx, {"class_iri": ANALYSIS, "iris": [row["iri"]],
                                     "reason": "the saved analysis failed okf-validate or okf-ground"})
        raise Failed([f"the analysis did not pass the checks, so it was removed again: {p.rule} {p.message}"
                      for p in checked.errors])
    return row["iri"], [f"{p.rule} {p.message}" for p in checked.warnings]
