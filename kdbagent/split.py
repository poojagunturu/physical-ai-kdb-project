"""Split a model row that ingest merged across papers, such as "Ours", into one model row per paper.

Several papers call their own model "Ours" in a table, and ingest matched the name to the row an earlier
paper made, so one row holds two models' evidence and results. This gives each paper its model back:

    uv run python -m kdbagent.split models/ours                     # lists the papers that need a name
    uv run python -m kdbagent.split models/ours 2411.19650=CogACT 2503.19757=Dita 2509.09674=SimpleVLA-RL
    uv run python -m kdbagent.split models/ours 2411.19650=CogACT ... --apply

A paper given the row's own name (models/act 2304.13705=ACT ...) stays on the row, which is then kept with
only those papers' evidence; give every paper that rightly names that model so, and list the others with
their own names. For each other paper it takes the row's evidence entries from that paper, and the results and trained_on rows
whose evidence is from that paper, and moves them to a model row with the given name: the existing row of
that name or alias if there is one (its evidence is kept and added to), or a new one. Then it deletes the
merged row, unless some papers stay on it. Without --apply it only prints the plan. Every write is an UpsertObjects or DeleteObjects
action, so the log shows it and a revert can undo it. Run okf-validate and okf-ground afterwards.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

from kdb_tools import config
from kdb_tools.actions.objects import DeleteObjects, UpsertObjects

from kdbagent import lake as KL
from kdbagent.write import CLASSES, norm, slug


def refs(value) -> list[dict]:
    if isinstance(value, str):
        value = json.loads(value) if value else []
    return [r for r in value or [] if isinstance(r, dict)]


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    apply = "--apply" in args
    args = [a for a in args if a != "--apply"]
    if not args:
        print(__doc__)
        return 2
    toml = KL.find_config()
    root = toml.absolute().parent / "kdb"
    ctx = KL.open_context(toml, root, model=config.load(toml).model)
    con = ctx.lake.con
    try:
        old = args[0] if args[0].startswith("http") else ctx.iri_base.rstrip("/") + "/" + args[0].strip("/")
        names = dict(a.split("=", 1) for a in args[1:])
        paper_of = {sha: Path(name).stem for sha, name in
                    con.execute("SELECT sha256, name FROM kdb.media WHERE annotates IS NULL").fetchall()}
        found = con.execute("SELECT title, evidence, model_class FROM models WHERE iri = ?", [old]).fetchone()
        if found is None:
            print(f"there is no model row {old}")
            return 1
        title, evidence, model_class = found

        # what belongs to which paper
        entries: dict[str, list[dict]] = defaultdict(list)
        for r in refs(evidence):
            entries[paper_of.get(r.get("sha256"), "?")].append(r)
        moves: dict[str, list[tuple[str, str]]] = defaultdict(list)  # paper -> (table, iri)
        for table in ("results", "trained_on"):
            for iri, ev in con.execute(f'SELECT iri, evidence FROM "{table}" WHERE model = ?', [old]).fetchall():
                papers = {paper_of.get(r.get("sha256"), "?") for r in refs(ev)}
                moves[papers.pop() if len(papers) == 1 else "?"].append((table, iri))
        papers = sorted(set(entries) | set(moves))
        print(f"{old} ({title!r}) holds:")
        for p in papers:
            print(f"  {p}: {len(entries.get(p, []))} evidence entries, {len(moves.get(p, []))} results and "
                  f"training links  -> {names.get(p, '(give a name: ' + p + '=Name)')}")
        drew = con.execute("SELECT iri FROM analyses WHERE list_contains(drew_on, ?)", [old]).fetchall()
        if "?" in papers:
            print("some rows are from no registered paper, or from several; fix those by hand")
            return 1
        missing = [p for p in papers if p not in names]
        if missing:
            print(f"give a model name for each paper, such as {missing[0]}=Name")
            return 1
        if drew:
            print(f"saved analyses draw on {old}: {', '.join(i for (i,) in drew)}; delete or re-save them after")

        # the target rows: an existing row of that name or alias, or a new one
        existing = {}
        for iri, t, aliases, ev in con.execute("SELECT iri, title, aliases, evidence FROM models").fetchall():
            if iri == old:
                continue
            for n in [t, *(aliases or [])]:
                if n:
                    existing.setdefault(norm(n), (iri, refs(ev)))
        keep = [p for p in papers if norm(names[p]) == norm(title)]
        model_rows, repoint = [], []
        for p in papers:
            name = names[p]
            if p in keep:
                print(f"  {p}: stays on {old}")
                continue
            if norm(name) in existing:
                iri, ev = existing[norm(name)]
                merged = ev + [r for r in entries.get(p, []) if r not in ev]
                print(f"  {p}: into the existing row {iri} ({len(ev)} + {len(merged) - len(ev)} evidence entries)")
                if len(merged) > len(ev):
                    model_rows.append({"iri": iri, "evidence": merged})
            else:
                if not entries.get(p):
                    print(f"  {p}: no evidence entry names the model in this paper, so a new row {name!r} would have "
                          "no evidence; give the name of a model row that exists")
                    return 1
                iri = f"{ctx.iri_base.rstrip('/')}/models/{slug(name)}"
                row = {"iri": iri, "title": name, "evidence": entries[p]}
                if model_class:
                    row["model_class"] = model_class
                model_rows.append(row)
                existing[norm(name)] = (iri, entries[p])
                print(f"  {p}: a new row {iri} with {len(entries[p])} evidence entries")
            repoint += [(table, r, iri) for table, r in moves.get(p, [])]
        kept = [r for p in keep for r in entries.get(p, [])]
        if keep:
            (aliases,) = con.execute("SELECT aliases FROM models WHERE iri = ?", [old]).fetchone()
            moved = {norm(names[p]) for p in papers if p not in keep}
            left = [a for a in aliases or [] if not any(m and m in norm(a) for m in moved)]
            update = {"iri": old}
            if len(kept) < len(refs(evidence)):
                update["evidence"] = kept
            if left != list(aliases or []):  # okf-validate: a name moved out may name only its own row
                update["aliases"] = left
                print(f"  {old} drops the aliases {[a for a in aliases if a not in left]}")
            if len(update) > 1:
                model_rows.append(update)
            print(f"then {len(repoint)} rows point to their paper's model, and {old} keeps {len(kept)} evidence entries")
        else:
            print(f"then {len(repoint)} rows point to their paper's model, and {old} is deleted")
        if not apply:
            print("nothing written; add --apply to do it")
            return 0

        if model_rows:
            UpsertObjects().submit(ctx, {"class_iri": CLASSES["models"], "rows": model_rows})
        for table in ("results", "trained_on"):
            rows = [{"iri": r, "model": m} for t, r, m in repoint if t == table]
            if rows:
                UpsertObjects().submit(ctx, {"class_iri": CLASSES[table], "rows": rows})
        if not keep:
            DeleteObjects().submit(ctx, {"class_iri": CLASSES["models"], "iris": [old],
                                         "reason": f"it merged the models of {', '.join(papers)}; each has its own now"})
        print("done; now run okf-validate and okf-ground")
        return 0
    finally:
        ctx.lake.close()


if __name__ == "__main__":
    raise SystemExit(main())