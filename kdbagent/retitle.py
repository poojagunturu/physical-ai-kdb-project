"""Set the title of every papers row from its PDF, with no model call and no cost.

An ingest before the title fix could write a title such as "M" or "π" (a drop cap or a lone symbol), and two
such titles make okf-validate refuse the kDB. Run this once after the fix, and again after later ingests:

    uv run python -m kdbagent.retitle
"""

from __future__ import annotations

import sys

import pdfplumber
from kdb_tools import config
from kdb_tools.actions.objects import UpsertObjects

from kdbagent import lake as KL
from kdbagent.write import CLASSES, paper_title


def main() -> int:
    toml = KL.find_config()
    root = toml.absolute().parent / "kdb"
    ctx = KL.open_context(toml, root, model=config.load(toml).model)
    try:
        rows = []
        for iri, title, arxiv_id in ctx.lake.con.execute('SELECT iri, title, arxiv_id FROM "papers" ORDER BY arxiv_id').fetchall():
            pdf = root / "papers" / f"{arxiv_id}.pdf"
            if not pdf.exists():
                print(f"{arxiv_id}: no {pdf}, left as it is")
                continue
            with pdfplumber.open(pdf) as doc:
                new = paper_title(doc, arxiv_id)
            if new != title:
                print(f"{arxiv_id}: {title!r} -> {new!r}")
                rows.append({"iri": iri, "title": new})
        if not rows:
            print("every title is already right")
            return 0
        params = {"class_iri": CLASSES["papers"], "rows": rows}
        UpsertObjects().submit(ctx, params, UpsertObjects().dry_run(ctx, params))
        print(f"retitled {len(rows)} papers")
    finally:
        ctx.lake.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
