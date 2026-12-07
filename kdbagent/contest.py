"""Contested claims: after a paper is ingested, record what it disputes in earlier papers.

`kdb ingest` runs this after the paper's rows are written, in the same command; on its own it runs as

    uv run python -m kdbagent.contest kdb/papers/2510.13626.pdf          # find and write
    uv run python -m kdbagent.contest kdb/papers/2510.13626.pdf --dry-run

It gathers NEW statements (the evidence entries the new paper put on rows) and OLD ones (entries from other
papers on rows about the same models: results on the same benchmarks, and sentences about those models),
and asks the model which OLD statements a NEW one contradicts or supersedes. Each pair it names becomes a
contested row:

    claim        <old row>#evidence/<n>       the statement that is disputed
    disputed_by  [<new row>#evidence/<m>]     the new paper's statements that dispute it
    evidence     copies of the entries named, so okf-ground checks both places in the PDFs

The model names statements by short ids (O3, N7), never IRIs, so it cannot mistype one. The rows are
written with UpsertObjects, checked with okf-validate and okf-ground, and deleted again if a check fails.
Nothing else in the lake changes. Rerunning it is safe: a pair already recorded keeps its row.
"""

from __future__ import annotations

import hashlib
import re
import sys
from dataclasses import dataclass
from pathlib import Path

from kdb_tools import config
from kdb_tools import media as M
from kdb_tools.actions import Context, Failed
from kdb_tools.actions.objects import DeleteObjects, UpsertObjects
from kdb_tools.tools import KdbTools
from pydantic import BaseModel, Field
from pydantic_ai import Agent, ModelRetry, RunContext
from pydantic_ai.usage import UsageLimits

from kdbagent import lake as KL
from kdbagent.library import AskTools, Library, refs_of
from kdbagent.write import slug

CONTESTED = "https://kdb.aegean.ai/vla/classes/contested"
KEYWORDS = re.compile(r"robust|generali[sz]|state[- ]of[- ]the[- ]art|outperform|success|perturb|language|instruction|"
                      r"camera|viewpoint|light|background|noise|layout|initial state|libero|zero-shot|unseen", re.I)
MAX_NEW, MAX_OLD, CUT = 60, 90, 220

INSTRUCTIONS = """\
A new robotics paper was just added to a library of vision-language-action (VLA) papers. You get NEW statements \
(from the new paper) and OLD statements (from earlier papers, about the same models). Find the OLD statements \
that a NEW statement contradicts or supersedes:
- an earlier paper claims something general about a model (robust, generalizes, follows language instructions, \
state of the art) and the new paper shows the same model failing or degrading, for example under camera \
viewpoint, robot initial state, language, lighting, background, sensor noise or object layout perturbations;
- a NEW result for the same model, benchmark or suite and conditions gives a clearly different value.
A result under different conditions (a perturbation the old one did not have) is NOT a dispute on its own: it \
disputes an OLD statement only when that statement claims the model works in general. Name only clear \
disputes, at most 12; none is a fine answer. Use only the ids given. In why, say in one sentence what conflicts.
"""


class Dispute(BaseModel):
    claim: str = Field(description="the id of the OLD statement that is disputed, such as O3")
    disputed_by: list[str] = Field(min_length=1, description="ids of the NEW statements that dispute it, such as N7")
    why: str = Field(description="one sentence: what conflicts")


class Disputes(BaseModel):
    disputes: list[Dispute] = Field(default_factory=list, max_length=12)


@dataclass
class Statement:
    id: str
    row: str
    index: int
    ref: dict
    text: str


def statements(lib: Library, sha: str) -> tuple[list[Statement], list[Statement]]:
    """NEW: the entries from the new paper; OLD: entries from other papers on rows about the same models."""
    new, touched_models, touched_benchmarks = [], set(), set()
    for table in ("results", "models", "trained_on", "datasets"):
        for row in lib.tables.get(table, []):
            for i, r in enumerate(refs_of(row.get("evidence"))):
                if r.get("sha256") != sha:
                    continue
                new.append((table, row, i, r))
                if table == "models":
                    touched_models.add(row["iri"])
                elif row.get("model"):
                    touched_models.add(row["model"])
                for col in ("benchmark", "suite"):
                    if row.get(col):
                        touched_benchmarks.add(row[col])
    old = []
    for table in ("results", "models"):
        for row in lib.tables.get(table, []):
            model = row["iri"] if table == "models" else row.get("model")
            if model not in touched_models:
                continue
            if table == "results" and not ({row.get("benchmark"), row.get("suite")} & touched_benchmarks):
                continue
            for i, r in enumerate(refs_of(row.get("evidence"))):
                if r.get("sha256") == sha:
                    continue
                text = str(r.get("quote") or r.get("value") or "")
                if table == "models" and not KEYWORDS.search(text):
                    continue
                old.append((table, row, i, r))

    def describe(table: str, row: dict, r: dict) -> str:
        text = str(r.get("quote") or r.get("value") or r.get("cell") or "")
        text = text if len(text) <= CUT else text[:CUT] + "..."
        paper = lib.paper(r.get("sha256"))
        if table == "results":
            cond = ", ".join(lib.name(row[c]) for c in ("suite", "benchmark", "perturbation", "embodiment") if row.get(c))
            return f"[{paper}] {lib.name(row.get('model'))} result ({cond}; {row.get('metric')} = {row.get('value')}): {text}"
        return f"[{paper}] {lib.name(row['iri'])}: {text}"

    # results with a perturbation and statements with keywords first, then cut to size
    new.sort(key=lambda x: (not x[1].get("perturbation"), not KEYWORDS.search(str(x[3].get("quote") or ""))))
    old.sort(key=lambda x: (x[0] != "models", lib.name(x[1].get("model") or x[1]["iri"])))
    out_new = [Statement(f"N{k + 1}", row["iri"], i, r, describe(t, row, r)) for k, (t, row, i, r) in enumerate(new[:MAX_NEW])]
    out_old = [Statement(f"O{k + 1}", row["iri"], i, r, describe(t, row, r)) for k, (t, row, i, r) in enumerate(old[:MAX_OLD])]
    return out_new, out_old


def find(model, settings, new: list[Statement], old: list[Statement]) -> Disputes:
    ids = {s.id for s in new + old}
    agent = Agent(model, output_type=Disputes, instructions=INSTRUCTIONS, retries=3, model_settings=settings or None)

    @agent.output_validator
    def known_ids(ctx: RunContext[None], out: Disputes) -> Disputes:
        for d in out.disputes:
            bad = [x for x in [d.claim, *d.disputed_by] if x not in ids]
            if bad:
                raise ModelRetry(f"there are no statements {bad}; use only the ids given")
            if not d.claim.startswith("O") or not all(x.startswith("N") for x in d.disputed_by):
                raise ModelRetry("claim is an OLD id (O...) and disputed_by holds NEW ids (N...)")
        return out

    prompt = "NEW statements:\n" + "\n".join(f"{s.id} {s.text}" for s in new) + \
             "\n\nOLD statements:\n" + "\n".join(f"{s.id} {s.text}" for s in old)
    return agent.run_sync(prompt, usage_limits=UsageLimits(request_limit=8)).output


def rows_for(ctx: Context, disputes: Disputes, new: list[Statement], old: list[Statement]) -> list[dict]:
    by_id = {s.id: s for s in new + old}
    out: dict[str, dict] = {}
    for d in disputes.disputes:
        c = by_id[d.claim]
        claim = f"{c.row}#evidence/{c.index}"
        iri = f"{ctx.iri_base.rstrip('/')}/contested/{slug(c.row.rsplit('/', 1)[-1], 40)}-" \
              f"{hashlib.sha256(claim.encode()).hexdigest()[:6]}"
        row = out.setdefault(iri, {"iri": iri, "claim": claim, "disputed_by": [], "evidence": [c.ref], "_why": d.why})
        for x in d.disputed_by:  # the same claim disputed twice: one row with every disputing statement
            s = by_id[x]
            ref = f"{s.row}#evidence/{s.index}"
            if ref != claim and ref not in row["disputed_by"]:
                row["disputed_by"].append(ref)
            if s.ref not in row["evidence"]:
                row["evidence"].append(s.ref)
    return [r for r in out.values() if r["disputed_by"]]


def contest(ctx: Context, pdf: Path, model, settings=None, dry_run: bool = False) -> list[str]:
    """Find and write the contested rows for the paper just ingested; returns lines to print."""
    sha = M.sha256_of(Path(pdf).read_bytes())
    lib = AskTools(ctx.root, ctx=ctx).library
    new, old = statements(lib, sha)
    lines = [f"contested: {len(new)} new statements, {len(old)} earlier ones about the same models"]
    if not new or not old:
        return lines + ["contested: nothing to compare, so no contested rows"]
    rows = rows_for(ctx, find(model, settings, new, old), new, old)
    for r in rows:
        lines.append(f"  {r['claim']}\n    disputed by {', '.join(r['disputed_by'])}\n    why: {r['_why']}")
    if not rows:
        return lines + ["contested: the model found no dispute"]
    if dry_run:
        return lines + [f"contested: {len(rows)} rows found; nothing written (--dry-run)"]
    for r in rows:
        r.pop("_why")
    UpsertObjects().submit(ctx, {"class_iri": CONTESTED, "rows": rows})
    checked = KdbTools(ctx.root, ctx=ctx).check_pages([f"contested/{r['iri']}" for r in rows])
    if checked.errors:
        DeleteObjects().submit(ctx, {"class_iri": CONTESTED, "iris": [r["iri"] for r in rows],
                                     "reason": "the contested rows failed okf-validate or okf-ground"})
        raise Failed([f"contested rows removed again: {p.rule} {p.path}: {p.message}" for p in checked.errors])
    return lines + [f"contested: {len(rows)} rows written and checked"]


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if not args:
        print(__doc__)
        return 2
    toml = KL.find_config()
    cfg = config.load(toml)
    ctx = KL.open_context(toml, toml.absolute().parent / "kdb", model=cfg.model)
    try:
        for line in contest(ctx, Path(args[0]), config.model_from(cfg), config.settings_from(cfg), "--dry-run" in args):
            print(line)
    except Failed as e:
        print(f"kdb contest: {e}", file=sys.stderr)
        return 1
    finally:
        ctx.lake.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())