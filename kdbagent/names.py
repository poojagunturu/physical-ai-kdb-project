"""Make every name in the kDB belong to one row, without a model call.

okf-validate refuses two pages that share a name (a title or an alias, compared by letters and digits only).
This finds those clashes in the lake and fixes them: a paper title is kept, then a model's names, then a
dataset's. A clashing alias is dropped; a clashing title gets ' (model)' or ' (dataset)' added. It lists the
changes and asks before it makes them:

    uv run python -m kdbagent.names
"""

from __future__ import annotations

import sys

from kdb_tools import config
from kdb_tools.actions.objects import UpsertObjects

from kdbagent import lake as KL
from kdbagent.write import CLASSES, norm


def main() -> int:
    toml = KL.find_config()
    root = toml.absolute().parent / "kdb"
    ctx = KL.open_context(toml, root, model=config.load(toml).model)
    try:
        con = ctx.lake.con
        owner: dict[str, str] = {}
        for iri, title in con.execute('SELECT iri, title FROM "papers"').fetchall():
            owner.setdefault(norm(title or ""), iri)
        changes: dict[str, list[dict]] = {}
        for table, suffix in (("models", "model"), ("datasets", "dataset")):
            rows = con.execute(f'SELECT iri, title, aliases FROM "{table}" ORDER BY iri').fetchall()
            for iri, title, aliases in rows:  # titles first, so an alias never takes a title's place
                if owner.setdefault(norm(title), iri) != iri:
                    new = f"{title} ({suffix})"
                    print(f"{table} {iri}: title {title!r} -> {new!r}")
                    owner.setdefault(norm(new), iri)
                    changes.setdefault(table, []).append({"iri": iri, "title": new})
            for iri, title, aliases in rows:
                keep = [a for a in (aliases or []) if owner.setdefault(norm(a), iri) == iri]
                if len(keep) != len(aliases or []):
                    print(f"{table} {iri}: aliases {list(aliases)} -> {keep}")
                    row = next((c for c in changes.get(table, []) if c["iri"] == iri), None)
                    if row is None:
                        changes.setdefault(table, []).append({"iri": iri, "aliases": keep})
                    else:
                        row["aliases"] = keep
        if not changes:
            print("every name already belongs to one row")
            return 0
        if input("make these changes? type yes: ").strip() != "yes":
            print("nothing changed")
            return 1
        for table, rows in changes.items():
            params = {"class_iri": CLASSES[table], "rows": rows}
            UpsertObjects().submit(ctx, params, UpsertObjects().dry_run(ctx, params))
            print(f"changed {len(rows)} rows of {table}")
    finally:
        ctx.lake.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())