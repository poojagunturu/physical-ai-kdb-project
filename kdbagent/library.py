"""The read side of the lake for `kdb ask`: rows, terms and papers, in shapes that keep tool results small.

Library holds, for one question, every row of the VLA tables, the ontology's Term pages with their
narrower terms, and which paper each registered PDF is. Its views replace IRIs by labels and an
evidence list by its size and papers, because the model needs the quotes only for the rows it cites
(evidence() returns those). Long lists are cut with a note that says how many were left out.

AskTools is KdbTools with a Library and a read-only SQL query. Nothing here writes to the lake.
"""

from __future__ import annotations

import json
import re
import threading
from dataclasses import dataclass, field
from pathlib import Path

from kdb_tools import bundle as B
from kdb_tools.tools import KdbTools, ToolInputError

from kdbagent.write import norm

# the tables of the VLA classes, in the order a reader meets them
TABLES = ("papers", "models", "datasets", "trained_on", "results", "contested", "computations", "analyses")
TEXT_COLUMNS = ("title", "aliases", "description", "claim", "question", "answer", "code")
SKIP = {"iri", "type", "team", "media"}
STOP = {"the", "a", "an", "of", "on", "in", "for", "and", "or", "to", "is", "are", "was", "were", "what", "which",
        "who", "how", "does", "do", "did", "with", "by", "from", "at", "as", "its", "their", "that", "this", "be",
        "model", "models", "paper", "papers", "report", "reported", "reports"}
LONG = 240  # characters of a text cell shown before it is cut
# pydantic-ai runs the sync tools of one model turn in parallel threads, and they share one DuckDB
# connection, whose results get mixed up when two threads query it at once: every tool holds this.
LAKE = threading.RLock()


@dataclass
class Term:
    iri: str
    rel: str  # its page, such as ontology/robotics/benchmarks/libero.md
    labels: list[str]  # the preferred label first
    broader: list[str] = field(default_factory=list)  # IRIs

    @property
    def label(self) -> str:
        return self.labels[0] if self.labels else self.iri.rsplit("/", 1)[-1]

    @property
    def folder(self) -> str:  # benchmarks, tasks, embodiments, perturbations, models, roles, collection
        return self.rel.split("/")[-2]


def load_terms(root: Path) -> dict[str, Term]:
    """Every Term page of the bundle by IRI. broader holds page paths; they become IRIs here."""
    pages = [p for p in B.load(Path(root)).concepts
             if (p.frontmatter or {}).get("type") == "Term" and isinstance((p.frontmatter or {}).get("iri"), str)]
    iri_of = {p.rel: p.frontmatter["iri"] for p in pages}
    out = {}
    for p in pages:
        fm = p.frontmatter
        labels = [str(x) for x in [fm.get("pref_label"), fm.get("title"), *(fm.get("alt_labels") or [])] if x]
        labels = list(dict.fromkeys(labels))
        broader = [iri_of.get(str(b).lstrip("/")) for b in fm.get("broader") or []]
        out[fm["iri"]] = Term(fm["iri"], p.rel, labels, [b for b in broader if b])
    return out


def refs_of(value) -> list[dict]:
    """The entries of an evidence cell, which may arrive as JSON text."""
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            return []
    return [r for r in value if isinstance(r, dict)] if isinstance(value, list) else []


def cut(items: list, limit: int, what: str) -> dict:
    """At most limit items, and a note on the rest so the model knows the list is not whole."""
    out = {what: items[:limit], "total": len(items)}
    if len(items) > limit:
        out["note"] = f"{len(items) - limit} more not shown; narrow the query or raise limit"
    return out


class Library:
    """The rows, terms and papers of one lake, in memory for one question."""

    def __init__(self, tables: dict[str, list[dict]], terms: dict[str, Term], papers: dict[str, str]):
        self.tables = tables  # table -> rows as KdbTools returns them (evidence parsed)
        self.terms = terms
        self.papers = papers  # sha256 -> paper id, such as 2406.09246
        self.rows = {r["iri"]: (t, r) for t, rows in tables.items() for r in rows}
        self.titles = {str(r.get("arxiv_id")): r.get("title") for r in tables.get("papers", [])
                       if r.get("arxiv_id") and r.get("title")}
        self.narrower: dict[str, set[str]] = {}
        for t in terms.values():
            for b in t.broader:
                self.narrower.setdefault(b, set()).add(t.iri)
        self._text: dict[str, tuple[str, str]] = {}

    # --- names ---

    def paper(self, sha: str | None) -> str:
        return self.papers.get(sha or "", (sha or "?")[:12])

    def name(self, iri) -> str:
        """A label for an IRI: a term's preferred label, a row's title, or the IRI itself."""
        if not isinstance(iri, str):
            return iri
        if iri in self.terms:
            return self.terms[iri].label
        if iri in self.rows:
            table, row = self.rows[iri]
            return str(row.get("title") or row.get("claim") or row.get("model") and self.name(row["model"]) or iri)
        if "#" in iri and iri.split("#", 1)[0] in self.rows:  # <row>#evidence/<n> or <row>#<column>
            base, frag = iri.split("#", 1)
            return f"{self.name(base)} #{frag}"
        return iri

    def with_narrower(self, iris: set[str]) -> set[str]:
        out, todo = set(iris), list(iris)
        while todo:
            for n in self.narrower.get(todo.pop(), ()):
                if n not in out:
                    out.add(n)
                    todo.append(n)
        return out

    def resolve_term(self, label: str, folders: tuple[str, ...], narrower: bool = True) -> set[str]:
        """The Term IRIs a label or IRI names in these ontology folders, with their narrower terms."""
        if label in self.terms:
            found = {label}
        else:
            want = norm(label)
            found = {t.iri for t in self.terms.values() if t.folder in folders and want in {norm(x) for x in t.labels}}
            if not found:  # a unique partial match, such as "spatial" for LIBERO-Spatial
                part = {t.iri for t in self.terms.values()
                        if t.folder in folders and want and any(want in norm(x) for x in t.labels)}
                found = part if len(part) == 1 else set()
        if not found:
            known = sorted({t.label for t in self.terms.values() if t.folder in folders})
            raise ToolInputError(f"no {'/'.join(folders)} term is called {label!r}; the terms are: {', '.join(known)}")
        return self.with_narrower(found) if narrower else found

    def resolve_rows(self, name: str, table: str) -> set[str]:
        """The rows of a table a name, alias or IRI names."""
        if name in self.rows:
            return {name}
        want = norm(name)
        rows = self.tables.get(table, [])
        keys = {r["iri"]: {norm(x) for x in [r.get("title") or "", *(r.get("aliases") or [])] if x} for r in rows}
        exact = {iri for iri, k in keys.items() if want in k}
        if exact:
            return exact
        part = {iri for iri, k in keys.items() if want and any(want in x or (len(x) > 2 and x in want) for x in k)}
        if part:
            return part
        close = sorted(r.get("title") or r["iri"] for r in rows
                       if any(w and w in norm(r.get("title") or "") for w in self._words(name)))[:20]
        hint = f"; similar: {', '.join(close)}" if close else "; use search to find it"
        raise ToolInputError(f"no row of {table} is called {name!r}{hint}")

    # --- views ---

    def compact(self, table: str, row: dict) -> dict:
        """A row with labels in place of IRIs, long text cut, and its evidence as a count and the papers."""
        out = {"iri": row["iri"], "table": table}
        for col, v in row.items():
            if col in SKIP or v is None or v == [] or v == "":
                continue
            if col == "evidence":
                refs = refs_of(v)
                out["evidence"] = len(refs)
                out["papers"] = sorted({self.paper(r.get("sha256")) for r in refs})
            elif isinstance(v, list):
                out[col] = [self.name(x) for x in v]
            elif isinstance(v, str):
                text = self.name(v)
                out[col] = text if len(text) <= LONG else text[:LONG] + "..."
            else:
                out[col] = v
        return out

    def find_row(self, ref: str) -> tuple[str, int | None]:
        """The IRI of the row a model names, and an evidence index if it named one. Takes the IRI, the IRI
        with #evidence/<n> (the form the sources print), a trailing slash or other case, or a unique title."""
        ref = ref.strip().strip("<>\"'")
        index = None
        m = re.match(r"^(.*)#evidence/(\d+)$", ref)
        if m:
            ref, index = m.group(1), int(m.group(2))
        ref = ref.split("#", 1)[0].rstrip("/")
        if ref in self.rows:
            return ref, index
        lower = {i.lower(): i for i in self.rows}
        if ref.lower() in lower:
            return lower[ref.lower()], index
        tail = [i for i in self.rows if i.lower().endswith("/" + ref.lower().lstrip("/"))]  # such as models/openvla
        if len(tail) == 1:
            return tail[0], index
        want = norm(ref)
        named = [i for i, (_, r) in self.rows.items()
                 if want and want in {norm(x) for x in [r.get("title") or "", *(r.get("aliases") or [])] if x}]
        if len(named) == 1:
            return named[0], index
        hint = f"; it could be: {', '.join(named[:8])}" if named else "; copy the iri of a row from search or find_results"
        raise ToolInputError(f"there is no row {ref!r}{hint}")

    def evidence(self, iri: str, indexes: list[int] | None = None, limit: int = 6) -> dict:
        """The entries of a row's evidence by index: paper, page, and the quote or table value. Indexes that
        do not exist are left out with a note, not refused, so one wrong number does not cost a retry."""
        iri, frag_index = self.find_row(iri)
        if indexes is None and frag_index is not None:
            indexes = [frag_index]
        table, row = self.rows[iri]
        refs = refs_of(row.get("evidence"))
        note = ""
        if indexes is not None:
            bad = [i for i in indexes if not 0 <= i < len(refs)]
            indexes = [i for i in indexes if 0 <= i < len(refs)]
            if bad:
                note = f"{iri} has evidence entries 0 to {len(refs) - 1}; {bad} do not exist"
                indexes = indexes or None  # nothing valid asked: show them all
        picked = [(i, refs[i]) for i in (indexes if indexes is not None else range(len(refs)))]
        entries = []
        for i, r in picked:
            e = {"index": i, "paper": self.paper(r.get("sha256")), "page": r.get("page")}
            for key in ("quote", "value", "sheet", "cell"):
                if r.get(key) is not None:
                    e[key] = r[key]
            entries.append(e)
        out = {"row": self.compact(table, row), **cut(entries, limit, "entries")}
        titles = {p: self.titles[p] for p in sorted({e["paper"] for e in entries[:limit]}) if p in self.titles}
        if titles:
            out["paper_titles"] = titles
        if note:
            out["note"] = (note + "; " + out["note"]) if "note" in out else note
        return out

    # --- searches ---

    @staticmethod
    def _words(text: str) -> list[str]:
        words = [norm(w) for w in re.findall(r"[^\s,;:()\[\]\"?!]+", text)]
        return [w for w in dict.fromkeys(words) if len(w) > 1 and w not in STOP]

    def _texts(self, table: str, row: dict) -> tuple[str, str]:
        """The row's name-like text (title, aliases, labels of its terms and rows) and its evidence text."""
        if row["iri"] not in self._text:
            head = []
            for col, v in row.items():
                if col in SKIP or col == "evidence" or v is None:
                    continue
                for x in v if isinstance(v, list) else [v]:
                    if isinstance(x, str) and (col in TEXT_COLUMNS or x in self.terms or x in self.rows):
                        head.append(self.name(x) if x in self.terms else x)
                        if x in self.terms:
                            head += self.terms[x].labels
            ev = [str(r.get("quote") or r.get("value") or "") for r in refs_of(row.get("evidence"))]
            self._text[row["iri"]] = (norm(" ".join(head)), norm(" ".join(ev)))
        return self._text[row["iri"]]

    def search(self, text: str, table: str | None = None, limit: int = 10) -> dict:
        """Rows whose names, terms or evidence quotes hold the words, best first: a word in the name
        counts three, one in a quote counts one, and rows that hold more of the words come first."""
        if table is not None and table not in self.tables:
            raise ToolInputError(f"there is no table {table!r}; the tables are: {', '.join(self.tables)}")
        words = self._words(text)
        if not words:
            raise ToolInputError("give some words to search for, such as a model, dataset or benchmark name")
        hits = []
        for t in [table] if table else self.tables:
            for row in self.tables[t]:
                head, ev = self._texts(t, row)
                matched = [w for w in words if w in head or w in ev]
                if matched:
                    score = sum(3 if w in head else 1 for w in matched)
                    hits.append((len(matched), score, t, row))
        hits.sort(key=lambda h: (-h[0], -h[1], TABLES.index(h[2]) if h[2] in TABLES else 99, h[3]["iri"]))
        return cut([dict(self.compact(t, r), matched=n) for n, _, t, r in hits], limit, "rows")

    def find_results(self, model: str | None = None, benchmark: str | None = None, task: str | None = None,
                     embodiment: str | None = None, perturbation: str | None = None, metric: str | None = None,
                     order: str | None = None, limit: int = 20) -> dict:
        """Results under the given conditions. A term includes its narrower terms, and a benchmark
        matches the benchmark or the suite column, so LIBERO finds every LIBERO suite."""
        want: list[tuple[tuple[str, ...], set[str]]] = []
        if benchmark:
            want.append((("benchmark", "suite"), self.resolve_term(benchmark, ("benchmarks",))))
        for col, value, folder in (("task", task, "tasks"), ("embodiment", embodiment, "embodiments"),
                                   ("perturbation", perturbation, "perturbations")):
            if value:
                want.append(((col,), self.resolve_term(value, (folder,))))
        models = self.resolve_rows(model, "models") if model else None
        out = []
        for row in self.tables.get("results", []):
            if models is not None and row.get("model") not in models:
                continue
            if metric and norm(metric) not in norm(str(row.get("metric") or "")):
                continue
            if all(any(row.get(c) in iris for c in cols) for cols, iris in want):
                out.append(row)
        if order not in (None, "highest", "lowest"):
            raise ToolInputError(f"order is highest, lowest or left out, not {order!r}")
        out.sort(key=lambda r: (self.name(r.get("model")), self.name(r.get("benchmark")), self.name(r.get("suite")),
                                self.name(r.get("perturbation")) or "", r["iri"]))
        if order:  # by value, rows with no number last
            out = [r for r in out if isinstance(r.get("value"), (int, float))] + \
                  [r for r in out if not isinstance(r.get("value"), (int, float))]
            numbered = [r for r in out if isinstance(r.get("value"), (int, float))]
            numbered.sort(key=lambda r: r["value"], reverse=order == "highest")
            out = numbered + out[len(numbered):]
        return cut([self.compact("results", r) for r in out], limit, "rows")

    def training(self, model: str | None = None, dataset: str | None = None, role: str | None = None,
                 limit: int = 20) -> dict:
        """Training links: which model was trained on which dataset, in which role (with narrower roles)."""
        models = self.resolve_rows(model, "models") if model else None
        datasets = self.resolve_rows(dataset, "datasets") if dataset else None
        roles = self.resolve_term(role, ("roles",)) if role else None
        out = [r for r in self.tables.get("trained_on", [])
               if (models is None or r.get("model") in models) and (datasets is None or r.get("dataset") in datasets)
               and (roles is None or r.get("role") in roles)]
        return cut([self.compact("trained_on", r) for r in out], limit, "rows")

    def list_terms(self, kind: str) -> list[dict]:
        """The terms of one kind, with their other labels and broader terms."""
        kinds = sorted({t.folder for t in self.terms.values()})
        if kind not in kinds:
            raise ToolInputError(f"there is no kind {kind!r}; the kinds are: {', '.join(kinds)}")
        return [{"label": t.label, "also": t.labels[1:], "broader": [self.name(b) for b in t.broader]}
                for t in sorted(self.terms.values(), key=lambda t: t.label) if t.folder == kind]


class AskTools(KdbTools):
    """KdbTools with the Library of its lake, built on first use, and a read-only SQL query."""

    @property
    def library(self) -> Library:
        with LAKE:
            if getattr(self, "_library", None) is None:
                self._library = self._load_library()
            return self._library

    def _load_library(self) -> Library:
        ctx = self._context()
        o = self._ontology()
        tables = {}
        for k in sorted(o.classes.values(), key=lambda k: TABLES.index(k.binding.table)
                        if k.binding and k.binding.table in TABLES else 99):
            if k.binding is None:
                continue
            try:
                tables[k.binding.table] = self._rows(k, {}, None)
            except ToolInputError:  # bound, but no table yet
                continue
        papers = {}
        for sha, name in ctx.lake.con.execute("SELECT sha256, name FROM kdb.media WHERE annotates IS NULL").fetchall():
            papers[sha] = Path(name or sha).stem
        return Library(tables, load_terms(self.root), papers)

    def table_columns(self) -> dict[str, list[str]]:
        o = self._ontology()
        return {k.binding.table: ["iri", *k.binding.columns] for k in o.classes.values()
                if k.binding and k.binding.table in self.library.tables}

    def sql(self, query: str, limit: int = 50) -> dict:
        """A SELECT over the lake's tables, run as a subquery so it cannot change anything."""
        with LAKE:
            return self._sql(query, limit)

    def _sql(self, query: str, limit: int) -> dict:
        ctx = self._context()
        q = query.strip().rstrip(";").strip()
        if ";" in q or not re.match(r"(?is)^(select|with)\b", q):
            raise ToolInputError("give one SELECT (or WITH ... SELECT) statement, with no semicolons")
        if not 1 <= limit <= 200:
            raise ToolInputError(f"limit is between 1 and 200, not {limit}")
        try:
            cur = ctx.lake.con.execute(f"SELECT * FROM ({q}) AS q LIMIT {limit + 1}")
        except Exception as e:  # a query the model should fix: duckdb names the problem
            raise ToolInputError(f"the query failed: {str(e).splitlines()[0]}") from e
        names = [d[0] for d in cur.description]
        rows = []
        for raw in cur.fetchall():
            row = {}
            for c, v in zip(names, raw):
                if c == "evidence":
                    refs = refs_of(v)
                    row[c] = f"{len(refs)} entries; read them with evidence(iri)"
                elif isinstance(v, str) and len(v) > LONG:
                    row[c] = v[:LONG] + "..."
                else:
                    row[c] = v if v is None or isinstance(v, (bool, int, float, str)) else str(v)
            rows.append(row)
        out = {"columns": names, "rows": rows[:limit]}
        if len(rows) > limit:
            out["note"] = f"more than {limit} rows; add a WHERE or an aggregate"
        return out