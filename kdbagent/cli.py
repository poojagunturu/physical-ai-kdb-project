"""The kdb command: lake init, ingest, ask, export and history.

kdb finds kdb.toml in the current folder or the nearest folder above it, and the kDB in the kdb
folder next to it, so you can run it from anywhere inside your project.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import duckdb
from kdb_tools import config, guard
from kdb_tools.actions import Failed
from kdb_tools.export import ExportError, export
from pydantic_ai.exceptions import AgentRunError

from . import ingest
from . import lake as KL
from . import ask
from . import contest
from . import history as H
from . import save as S
from . import show as SH
from .citations import render, resolve
from .library import AskTools


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="kdb")
    p.add_argument("--config", type=Path, help="kdb.toml; default: the nearest one in or above this folder")
    p.add_argument("--kdb", type=Path, help="the kDB bundle; default: the kdb folder next to kdb.toml")
    sub = p.add_subparsers(dest="cmd", required=True)
    lake = sub.add_parser("lake", help="set up your lake").add_subparsers(dest="lake_cmd", required=True)
    init = lake.add_parser("init", help="make the lake, seed the ontologies and bind the tables")
    init.add_argument("--team", required=True, help="your team or student id, such as team-7; it goes into every IRI")
    i = sub.add_parser("ingest", help="add one paper to the lake")
    i.add_argument("pdf", type=Path)
    i.add_argument("--origin", help="where the PDF came from; default: its arXiv page")
    i.add_argument("--no-contest", action="store_true", help="skip recording what the paper disputes")
    a = sub.add_parser("ask", help="answer a question from the lake")
    a.add_argument("question")
    a.add_argument("--show", action="store_true", help="show each cited region with its highlight")
    a.add_argument("--save", action="store_true", help="file the answer back into the lake as an Analysis row")
    a.add_argument("--json", action="store_true", help="print the answer as JSON instead of text")
    a.add_argument("--no-open", action="store_true", help="with --show, do not open the page in a browser")
    e = sub.add_parser("export", help="write the lake into a folder to submit, such as your shared Drive folder")
    e.add_argument("out", type=Path)
    h = sub.add_parser("history", help="list earlier questions, answers and citations")
    h.add_argument("id", type=int, nargs="?", help="show one question in full")
    h.add_argument("--limit", type=int, default=20, help="how many questions to list (default 20)")
    h.add_argument("--show", action="store_true", help="with an id: show its cited regions again")
    h.add_argument("--save", action="store_true", help="with an id: file that answer as an Analysis row")
    h.add_argument("--no-open", action="store_true", help="with --show, do not open the page in a browser")
    args = p.parse_args(argv)
    toml = args.config or KL.find_config()
    root = args.kdb or toml.absolute().parent / "kdb"
    name = "lake init" if args.cmd == "lake" else args.cmd
    try:
        if args.cmd == "lake":
            for line in KL.init(toml, root, args.team):
                print(line)
            print(f"the lake of {args.team} is ready")
        elif args.cmd == "export":
            print(f"exported to {export(KL.lake_config(toml), root, args.out)}")
        elif args.cmd == "ingest":
            return _ingest(toml, root, args)
        elif args.cmd == "history":
            return _history(toml, root, args)
        else:
            return _ask(toml, root, args)
    except NotImplementedError as e:
        print(f"kdb {name}: not written yet: {e}", file=sys.stderr)
        return 2
    except FileNotFoundError as e:
        if Path(e.filename or "") != toml:
            raise
        print(f"kdb {name}: there is no {toml}; copy kdb.toml.example to kdb.toml", file=sys.stderr)
        return 1
    except AgentRunError as e:  # the model gave up, ran out of retries or hit a usage limit
        print(f"kdb {name}: the model run failed: {e}", file=sys.stderr)
        return 1
    except (KL.LakeError, ExportError, Failed, config.ConfigError, guard.PromptTooLong, duckdb.Error) as e:
        print(f"kdb {name}: {e}", file=sys.stderr)
        return 1
    return 0


def _ask(toml: Path, root: Path, args) -> int:
    cfg = config.load(toml)
    guard.check(args.question, cfg.context)
    ctx = KL.open_context(toml, root, model=cfg.model)
    try:
        tools, usage = AskTools(ctx.root, ctx=ctx), {}
        out = ask.answer(ask.make_agent(config.model_from(cfg), config.settings_from(cfg)), ctx, args.question,
                         usage=usage, tools=tools)
        cites = resolve(out, tools.library)
        version = H.kdb_version(ctx.root, ctx.lake.snapshot())
        printed = render(args.question, out, cites)
        with H.History(H.path_for(toml)) as hist:
            qid = hist.add(args.question, out, printed, cites, cfg.model, version, usage)
            tokens = f", {usage['input_tokens']} tokens in" if usage.get("input_tokens") is not None else ""
            footer = f"(history #{qid}: {version}{tokens})"
            print(out.model_dump_json(indent=1) if args.json else f"{printed}\n\n{footer}")
            if args.show:
                _show(ctx, toml, qid, printed, cites, args.no_open)
            if args.save:
                _save(ctx, hist, qid, args.question, [c.text for c in out.claims], cites)
    finally:
        ctx.lake.close()
    return 0


def _history(toml: Path, root: Path, args) -> int:
    path = H.path_for(toml)
    if args.id is None:
        if args.show or args.save:
            raise KL.LakeError("give the id of the question to show or save, such as kdb history 3 --show")
        rows = []
        if path.exists():
            with H.History(path) as hist:
                rows = hist.recent(args.limit)
        print(H.listing(rows))
        return 0
    if not path.exists():
        raise KL.LakeError(f"there is no history yet at {path}")
    with H.History(path) as hist:
        row = hist.get(args.id)
        if row is None:
            raise KL.LakeError(f"there is no question #{args.id} in the history")
        cites = H.stored_citations(hist.citations(args.id))
        print(H.detail(row, cites))
        if args.show or args.save:
            cfg = config.load(toml)
            ctx = KL.open_context(toml, root, model=cfg.model)
            try:
                if args.show:
                    _show(ctx, toml, args.id, row["answer"], cites, args.no_open)
                if args.save:
                    claims = [c["text"] for c in json.loads(row["claims"])]
                    _save(ctx, hist, args.id, row["question"], claims, cites)
            finally:
                ctx.lake.close()
    return 0


def _show(ctx, toml: Path, qid: int, printed: str, cites, no_open: bool) -> None:
    if not cites:
        print("nothing to show: the answer cites no evidence")
        return
    folder = toml.absolute().parent / "show" / str(qid)
    shown = SH.show(ctx, cites, folder)
    page = SH.write_page(folder, printed, shown)
    print("\n" + SH.report(shown, page))
    if not no_open:
        SH.open_page(page)


def _save(ctx, hist, qid: int, question: str, claims: list[str], cites) -> None:
    iri, warnings = S.save(ctx, S.analysis_row(ctx, question, claims, cites))
    hist.mark_saved(qid, iri)
    print(f"\nsaved as {iri} (okf-validate and okf-ground pass on analyses/{iri})")
    for w in warnings:
        print(f"warning {w}")


def _ingest(toml: Path, root: Path, args) -> int:
    cfg = config.load(toml)
    agent = ingest.make_agent(config.model_from(cfg), root, config.settings_from(cfg))
    ctx = KL.open_context(toml, root, model=cfg.model)
    try:
        done = ingest.ingest(ctx, args.pdf, agent, cfg.context, origin=args.origin)
    finally:
        ctx.lake.close()
    print(f"{len(done.facts)} facts, {len(done.rows)} rows written")
    for problem in done.checked.errors + done.checked.warnings:
        print(f"{problem.level} {problem.rule} {problem.path}: {problem.message}")
    if done.checked.errors:
        return 1
    if not args.no_contest:  # the rows are in: a failure here keeps them, and kdbagent.contest can run again
        ctx = KL.open_context(toml, root, model=cfg.model)
        try:
            for line in contest.contest(ctx, args.pdf, config.model_from(cfg), config.settings_from(cfg)):
                print(line)
        except (Failed, AgentRunError) as e:
            print(f"kdb ingest: the rows are written, but recording contested claims failed: {e}\n"
                  f"run it again with: uv run python -m kdbagent.contest {args.pdf}", file=sys.stderr)
            return 1
        finally:
            ctx.lake.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())