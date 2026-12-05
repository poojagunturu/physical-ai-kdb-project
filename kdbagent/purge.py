"""Delete every row of results, trained_on, models and datasets that this team wrote, with the DeleteObjects action.

Use it once after an ingest wrote rows that okf-validate refuses, then ingest again:

    uv run python -m kdbagent.purge

It leaves the papers rows, the media, the ontology and the log alone; each deletion is logged, so the
kDB still shows how it got where it is. It lists what it will delete and asks before it does.
"""

from __future__ import annotations

import sys
from pathlib import Path

from kdb_tools import config
from kdb_tools.actions.objects import DeleteObjects

from kdbagent import lake as KL
from kdbagent.write import CLASSES

TABLES = ("results", "trained_on", "datasets", "models")  # rows that point at others first


def main() -> int:
    toml = KL.find_config()
    root = toml.absolute().parent / "kdb"
    ctx = KL.open_context(toml, root, model=config.load(toml).model)
    try:
        plan = {}
        for table in TABLES:
            iris = [r[0] for r in ctx.lake.con.execute(f'SELECT iri FROM "{table}" WHERE team = ?', [ctx.team]).fetchall()]
            if iris:
                plan[table] = iris
        if not plan:
            print("nothing to delete")
            return 0
        for table, iris in plan.items():
            print(f"{table}: {len(iris)} rows")
        if input("delete them? type yes: ").strip() != "yes":
            print("nothing deleted")
            return 1
        for table, iris in plan.items():
            params = {"class_iri": CLASSES[table], "iris": iris, "reason": "rewriting these rows after okf-validate refused them"}
            DeleteObjects().submit(ctx, params, DeleteObjects().dry_run(ctx, params))
            print(f"deleted {len(iris)} rows of {table}")
    finally:
        ctx.lake.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())