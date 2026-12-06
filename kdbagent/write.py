"""write_rows: turn the extracted facts into rows of the VLA tables, with evidence okf-ground can check.

For one paper it does this:

  1. Reads the facts into drafts of rows: papers, models, datasets, trained_on, results. One entity
     gets one row. A name is matched to a row already in the lake by its title or an alias, so a
     model met in a second paper adds its aliases and evidence to the row the first paper made.
  2. Gives every row its evidence as MediaRefs of the paper: a page, a bbox from the PDF, and the quote
     (a sentence) or the value (a table cell). A result read from a table is cited by its cell, found
     with kdbagent.parse, so equal values in different tables are told apart.
  3. Writes each table with UpsertObjects: dry_run first, which refuses a row whose columns or terms are
     wrong, drops those rows and reports them, then submit.
  4. Highlights every cited quote and value in the paper's annotated copy and registers that copy with
     RegisterMedia, giving annotates the sha256 of the paper.

What it does not do: contested claims (they point at entries of other rows' evidence, so they come
after these rows), the computations and analyses tables, and ontology terms. A label with no term in
the ontology is not invented: the fact that needs it is skipped and printed to stderr.
"""

from __future__ import annotations

import json
import re
import sys
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

import pdfplumber
from kdb_tools import bundle as B
from kdb_tools.actions import Failed
from kdb_tools.actions.objects import RegisterMedia, UpsertObjects, read_row
from kdb_tools.annotate import highlight
from kdb_tools.locate import find_quote

from kdbagent import parse
from kdbagent.facts import Fact

VLA = "https://kdb.aegean.ai/vla/classes/"
CLASSES = {
    "papers": VLA + "paper",
    "models": VLA + "model",
    "datasets": VLA + "dataset",
    "trained_on": VLA + "trained-on",
    "results": VLA + "result",
}
ORDER = ("papers", "models", "datasets", "trained_on", "results")

# the folder of the ontology that holds the terms each field names
FOLDERS = {
    "benchmark": "benchmarks",
    "suite": "benchmarks",
    "embodiment": "embodiments",
    "perturbation": "perturbations",
    "task": "tasks",
    "role": "roles",
    "collection": "collection",
    "model_class": "models",
}


def norm(text: str) -> str:
    """A name the way okf-validate compares names: NFKC, pi for π, lower case, letters and digits only."""
    text = unicodedata.normalize("NFKC", text).replace("π", "pi").replace("Π", "pi").lower()
    return re.sub(r"[^0-9a-z]", "", text)


GENERIC = ("datasets", "dataset", "data", "models", "model")


def loose(text: str) -> str:
    """norm without a trailing generic word, so 'Open X-Embodiment' and 'Open X-Embodiment Dataset' agree."""
    key = norm(text)
    for word in GENERIC:
        if key.endswith(word) and len(key) > len(word):
            return key[: -len(word)]
    return key


def slug(text: str, limit: int = 60) -> str:
    text = unicodedata.normalize("NFKC", text).replace("π", "pi").replace("Π", "pi").lower()
    return re.sub(r"[^a-z0-9]+", "-", text).strip("-")[:limit].strip("-") or "x"


# ---------------------------------------------------------------------------------------------
# ontology terms


class Terms:
    """The Terms of the ontology, found by their labels. A label matches a term's preferred label, its
    title or an alternative label, ignoring case, spaces and punctuation."""

    def __init__(self, terms: list[tuple[str, list[str]]]):
        self.terms = terms  # (iri, labels), the preferred label first

    @classmethod
    def from_bundle(cls, root: Path) -> "Terms":
        out = []
        for page in B.load(Path(root)).concepts:
            fm = page.frontmatter or {}
            if fm.get("type") == "Term" and isinstance(fm.get("iri"), str):
                labels = [fm.get("pref_label"), fm.get("title"), *(fm.get("alt_labels") or [])]
                out.append((fm["iri"], [str(x) for x in labels if x]))
        return cls(out)

    def find(self, label: str, field: str) -> str | None:
        want, folder = norm(label), FOLDERS[field]
        for iri, labels in self.terms:
            if iri.rstrip("/").split("/")[-2] == folder and want in {norm(x) for x in labels}:
                return iri
        return None

    def labels(self, field: str) -> list[str]:
        folder = FOLDERS[field]
        return [labels[0] for iri, labels in self.terms if labels and iri.rstrip("/").split("/")[-2] == folder]


def term_guide(root: Path) -> str:
    """The labels the model may use, for the end of its instructions."""
    terms = Terms.from_bundle(root)
    lines = ["Labels you may use:"]
    for name, fields in (("benchmark and suite", "benchmark"), ("embodiment", "embodiment"), ("perturbation", "perturbation"),
                         ("task", "task"), ("role", "role"), ("collection", "collection"), ("model_class", "model_class")):
        lines.append(f"- {name}: {', '.join(terms.labels(fields))}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------------------------
# evidence


@dataclass
class Ref:
    """A MediaRef in the making: a quote or a table value, where it is on a page."""

    page: int
    bbox: list[float]
    quote: str | None = None
    value: str | None = None

    @property
    def text(self) -> str:
        return self.quote if self.quote is not None else (self.value or "")

    def media_ref(self, sha256: str) -> dict:
        out = {"sha256": sha256, "page": self.page, "bbox": [round(v, 2) for v in self.bbox]}
        if self.quote is not None:
            out["quote"] = self.quote
        if self.value is not None:
            out["value"] = self.value
        return out


def similar(a: str | None, b: str | None) -> bool:
    na, nb = norm(a or ""), norm(b or "")
    return bool(na) and bool(nb) and (na in nb or nb in na)


class Evidence:
    """Where a fact's evidence is in the paper's PDF."""

    def __init__(self, pdf: Path):
        self.path = Path(pdf)
        self.doc = pdfplumber.open(self.path)
        self._parsed: list | None = None  # the pages as kdbagent.parse reads them, made once

    def close(self) -> None:
        self.doc.close()

    def sentence(self, page: int, text: str) -> Ref | None:
        if not 1 <= page <= len(self.doc.pages):
            return None
        boxes = find_quote(self.doc.pages[page - 1], text)
        return Ref(page, boxes[0], quote=text) if boxes else None

    def cell(self, fact: Fact) -> tuple[Ref | None, str]:
        """The table cell a result fact names, or why it cannot be told from the others."""
        value = (fact.value or "").strip()
        if self._parsed is None:
            self._parsed = parse.parse_pdf(self.path)
        if not 1 <= fact.page <= len(self._parsed):
            return None, f"page {fact.page} is not in the paper"
        every = self._parsed[fact.page - 1].cells()
        cells = [c for c in every if c.text == value] or [c for c in every if c.text == value.rstrip("%")]
        if not cells:
            return None, f"no table cell on page {fact.page} holds {value!r}"
        for want, have in ((fact.row_label, lambda c: c.row_label), (fact.column_header, lambda c: c.col_header),
                           (fact.table_context, lambda c: c.context)):
            if want and len(cells) > 1:
                cells = [c for c in cells if similar(want, have(c))] or cells
        if len(cells) > 1:
            return None, f"{len(cells)} cells on page {fact.page} hold {value!r}; name its row, column and table"
        return Ref(fact.page, list(cells[0].bbox), value=cells[0].text), ""


def paper_title(doc: pdfplumber.PDF, fallback: str) -> str:
    """The title on the first page: the lines set larger than the body text, taking the typical size of a
    line, not its largest letter, so a drop cap does not win and small capitals do not lose their letters."""
    page = doc.pages[0]
    words = page.extract_words(extra_attrs=["size"], keep_blank_chars=False)
    if not words:
        return fallback
    body = sorted(w["size"] for w in words)[len(words) // 2]
    lines: list[list[dict]] = []
    for w in sorted((w for w in words if w["top"] < page.height * 0.45), key=lambda w: (w["top"], w["x0"])):
        if lines and abs(lines[-1][0]["top"] - w["top"]) < 3:
            lines[-1].append(w)
        else:
            lines.append([w])

    def typical(line):
        return sorted(w["size"] for w in line)[len(line) // 2]

    def chars(line):
        return sum(len(w["text"]) for w in line)

    big = [ln for ln in lines if len(ln) >= 2 and chars(ln) >= 6 and typical(ln) >= body * 1.25]
    if not big:
        return fallback
    top = max(typical(ln) for ln in big)
    # a one-word line of title size ('OpenVLA:') belongs to the title; a drop cap is one letter, so it does not
    shout = [ln for ln in lines if len(ln) == 1 and chars(ln) >= 5 and top - 1.5 <= typical(ln) <= top * 1.6]
    title: list[list[dict]] = []
    for ln in lines:  # the first run of lines at that size, in reading order
        if (ln in big and typical(ln) >= top - 1.5) or ln in shout:
            title.append(ln)
        elif title:
            break
    text = " ".join(w["text"] for ln in title for w in sorted(ln, key=lambda w: w["x0"]))
    return re.sub(r"\s+", " ", text).strip() or fallback


def number(value: str) -> float | None:
    m = re.search(r"-?\d+(?:\.\d+)?", value.replace(",", "").replace("−", "-"))
    return float(m.group()) if m else None


# ---------------------------------------------------------------------------------------------
# drafts of rows


@dataclass
class Draft:
    table: str
    name: str
    iri: str = ""
    aliases: list[str] = field(default_factory=list)
    description: str | None = None
    model_class: str | None = None
    collection: list[str] = field(default_factory=list)
    refs: list[Ref] = field(default_factory=list)

    def names(self) -> list[str]:
        return [self.name, *self.aliases]


class Resolver:
    """One entity, one row. okf-validate refuses two rows that share a name, so the names a paper gives
    one model or dataset are gathered into one draft first. A name is another entity's alias only when
    it differs from that entity's name by no more than a generic word ('dataset', 'model'); any other
    alias that clashes is dropped, so 'pi0 + FAST' stays a model of its own."""

    def __init__(self, table: str):
        self.table = table
        self.drafts: list[Draft] = []
        self.owner: dict[str, Draft] = {}  # norm(name) -> the draft that has it
        self.primary: dict[str, Draft] = {}  # loose(name) -> the draft it is the name of

    def find(self, name: str) -> Draft | None:
        return self.primary.get(loose(name)) or self.owner.get(norm(name))

    def add(self, name: str, aliases: list[str]) -> Draft:
        d = self.primary.get(loose(name))
        if d is None:
            d = self.owner.get(norm(name))
            if d is not None and norm(name) in {norm(a) for a in d.aliases}:  # a name beats an alias
                d.aliases = [a for a in d.aliases if norm(a) != norm(name)]
                self.owner.pop(norm(name))
                d = None
        if d is None:
            d = Draft(self.table, name)
            self.drafts.append(d)
            self.primary[loose(name)] = d
            self.owner[norm(name)] = d
        for a in aliases:
            k = norm(a)
            if not k or k == norm(d.name) or a in d.aliases:
                continue
            other = self.owner.get(k)
            if other is None:
                d.aliases.append(a)
                self.owner[k] = d
            elif other is not d and loose(a) == loose(other.name) == loose(d.name):
                pass  # the same entity named twice; the facts already share a draft
        return d


class Builder:
    def __init__(self, ctx, paper, terms: Terms, evidence: Evidence):
        self.ctx, self.paper, self.terms, self.evidence = ctx, paper, terms, evidence
        self.resolvers = {"models": Resolver("models"), "datasets": Resolver("datasets")}
        self.paper_names: dict[str, str] = {}  # the paper being written: norm(title) -> its IRI
        self.known: dict[str, dict[str, str]] = {}  # table -> norm(title or alias) -> iri, from the lake
        self.rows: dict[str, list[dict]] = {t: [] for t in ORDER}
        self.skipped: list[str] = []
        self.refs: list[Ref] = []

    def iri(self, table: str, key: str) -> str:
        return f"{self.ctx.iri_base.rstrip('/')}/{table}/{slug(key)}"

    def lake_names(self, table: str) -> dict[str, str]:
        if table not in self.known:
            names: dict[str, str] = {}
            for iri, title, aliases in self.ctx.lake.con.execute(f'SELECT iri, title, aliases FROM "{table}"').fetchall():
                for x in [title, *(aliases or [])]:
                    if x:
                        names[norm(x)] = iri
            self.known[table] = names
        return self.known[table]

    def taken_names(self) -> dict[str, str]:
        """Every name a paper, model or dataset row has (the lake's rows and this paper's own), and the IRI that
        has it. Paper titles come first: a title is what it is, so a model or dataset gives way to it."""
        taken: dict[str, str] = dict(self.paper_names)
        try:
            for iri, title in self.ctx.lake.con.execute('SELECT iri, title FROM "papers"').fetchall():
                if title:
                    taken.setdefault(norm(title), iri)
        except Exception:  # a lake without a papers table has no paper names to avoid
            pass
        for table in ("models", "datasets"):
            for k, iri in self.lake_names(table).items():
                taken.setdefault(k, iri)
        return taken

    def draft(self, table: str, name: str) -> Draft:
        """The draft of this entity, made when a fact names it and no entity fact did."""
        r = self.resolvers[table]
        d = r.find(name) or r.add(name, [])
        if not d.iri:
            lake = self.lake_names(table)
            hit = next((lake[norm(n)] for n in d.names() if norm(n) in lake), None)
            d.iri = hit or self.iri(table, d.name)
        return d

    def skip(self, fact: Fact, why: str) -> None:
        self.skipped.append(f"{fact.kind} {fact.entity!r} (page {fact.page}): {why}")

    def term(self, fact: Fact, field_name: str, label: str | None) -> str | None | bool:
        """The term IRI for a label; None when there is no label; False when the label has no term."""
        if not label:
            return None
        iri = self.terms.find(label, field_name)
        if iri is None:
            self.skip(fact, f"no {field_name} term for {label!r}")
            return False
        return iri

    def add_ref(self, d: Draft, ref: Ref | None) -> None:
        if ref is not None:
            d.refs.append(ref)
            self.refs.append(ref)

    # one fact at a time

    def read(self, facts: list[Fact]) -> None:
        entity_facts = [f for f in facts if f.kind in ("model", "dataset")]
        for f in entity_facts:  # first every name, so that merging is settled before any row has an IRI
            self.resolvers["models" if f.kind == "model" else "datasets"].add(f.entity, f.aliases)
        for f in entity_facts:
            self.entity(f)
        for f in facts:
            if f.kind == "trained_on":
                self.trained_on(f)
            elif f.kind == "result":
                self.result(f)
        self.entities()

    def entity(self, f: Fact) -> None:
        table = "models" if f.kind == "model" else "datasets"
        d = self.draft(table, f.entity)
        d.description = d.description or f.description
        if f.kind == "model" and f.model_class:
            iri = self.term(f, "model_class", f.model_class)
            if iri:
                d.model_class = iri
        if f.kind == "dataset":
            for label in f.collection:
                iri = self.term(f, "collection", label)
                if iri and iri not in d.collection:
                    d.collection.append(iri)
        ref = self.evidence.sentence(f.page, f.quote)
        if ref is None:
            self.skip(f, "its quote is not on the page")
        self.add_ref(d, ref)

    def trained_on(self, f: Fact) -> None:
        role = self.term(f, "role", f.role)
        if not role:
            return self.skip(f, "no role term") if role is None else None
        ref = self.evidence.sentence(f.page, f.quote)
        if ref is None:
            return self.skip(f, "its quote is not on the page")
        model, dataset = self.draft("models", f.entity), self.draft("datasets", f.dataset or "")
        self.refs.append(ref)
        self.rows["trained_on"].append({
            "iri": self.iri("trained_on", f"{model.name}-{dataset.name}-{slug(f.role or '')}"),
            "model": model.iri, "dataset": dataset.iri, "role": role,
            "evidence": [ref.media_ref(self.paper.sha256)],
        })

    def result(self, f: Fact) -> None:
        conditions = {}
        for name in ("benchmark", "suite", "task", "embodiment", "perturbation"):
            iri = self.term(f, name, getattr(f, name))
            if iri is False:
                return  # a condition with no term: the result would state the wrong conditions without it
            conditions[name] = iri
        missing = [n for n in ("benchmark", "suite", "task", "embodiment") if not conditions[n]]
        if missing:  # okf-validate: a Result needs all four
            return self.skip(f, f"a result needs {', '.join(missing)} (okf-validate); none was given")
        value = number(f.value or "")
        if value is None:
            return self.skip(f, f"{f.value!r} is not a number")
        if f.row_label or f.column_header:
            ref, why = self.evidence.cell(f)
        else:
            ref, why = self.evidence.sentence(f.page, f.quote), "its quote is not on the page"
        if ref is None:
            return self.skip(f, why)
        model = self.draft("models", f.entity)
        self.refs.append(ref)
        where = hash6(f"{f.page}|{f.row_label}|{f.column_header}|{f.table_context}|{ref.bbox}")
        label = f.suite or f.benchmark
        row = {
            "iri": self.iri("results", f"{self.paper.arxiv_id}-{model.name}-{label}-{f.metric}-{where}"),
            "title": f"{model.name} {f.metric} on {label}: {f.value}",
            "model": model.iri, "metric": f.metric, "value": value,
            "trials_reported": bool(f.trials_reported),
            "evidence": [ref.media_ref(self.paper.sha256)],
        }
        row.update({k: v for k, v in conditions.items() if v})
        if f.trials is not None:
            row["trials"] = f.trials
        self.rows["results"].append(row)

    def entities(self) -> None:
        """One row for each model and dataset, merged with the row the lake already has. A dataset with no
        collection term is not written (okf-validate wants one), and nor is a trained_on row that names it."""
        dropped: set[str] = set()
        taken = self.taken_names()
        for table, r in self.resolvers.items():
            for d in r.drafts:
                if not d.iri:
                    self.draft(table, d.name)
                old = read_row(self.ctx, table, d.iri) or {}
                title = old.get("title") or d.name
                if taken.get(norm(title), d.iri) != d.iri:
                    # okf-validate: no two pages share a name, even a model and a dataset ('ALOHA')
                    title = f"{title} ({'model' if table == 'models' else 'dataset'})"
                    self.skipped.append(f"{table} {d.name!r}: another row has this name, so its title is {title!r}")
                taken.setdefault(norm(title), d.iri)
                row = {"iri": d.iri, "title": title}
                aliases = [a for a in (old.get("aliases") or []) if taken.get(norm(a), d.iri) == d.iri]
                for a in [*d.aliases, *([d.name] if norm(row["title"]) != norm(d.name) else [])]:
                    if taken.get(norm(a), d.iri) != d.iri:
                        continue  # another row already has this name
                    taken.setdefault(norm(a), d.iri)
                    if a not in aliases and norm(a) != norm(row["title"]):
                        aliases.append(a)
                if aliases:
                    row["aliases"] = aliases
                if d.description and not old.get("description"):
                    row["description"] = d.description
                if table == "models" and d.model_class and not old.get("model_class"):
                    row["model_class"] = d.model_class
                if table == "datasets":
                    merged = list(dict.fromkeys([*(old.get("collection") or []), *d.collection]))
                    if not merged:
                        dropped.add(d.iri)
                        self.skipped.append(f"dataset {d.name!r}: no collection term, so no row (okf-validate)")
                        continue
                    row["collection"] = merged
                evidence = json.loads(old["evidence"]) if old.get("evidence") else []
                for ref in d.refs:
                    made = ref.media_ref(self.paper.sha256)
                    if made not in evidence:
                        evidence.append(made)
                if evidence:
                    row["evidence"] = evidence
                self.rows[table].append(row)
        kept = []
        for row in self.rows["trained_on"]:
            if row["dataset"] in dropped:
                self.skipped.append(f"trained_on {row['iri']}: its dataset has no row")
            else:
                kept.append(row)
        self.rows["trained_on"] = kept

    def paper_row(self) -> None:
        title = paper_title(self.evidence.doc, self.paper.arxiv_id)
        iri = self.iri("papers", self.paper.arxiv_id)
        self.paper_names[norm(title)] = iri
        self.rows["papers"].append({"iri": iri, "title": title, "arxiv_id": self.paper.arxiv_id, "media": self.paper.sha256})


def hash6(text: str) -> str:
    import hashlib
    return hashlib.sha1(text.encode()).hexdigest()[:6]


# ---------------------------------------------------------------------------------------------
# writing


def merged(rows: list[dict]) -> list[dict]:
    """One row for each IRI: facts that make the same row add their evidence to it."""
    out: dict[str, dict] = {}
    for row in rows:
        if row["iri"] not in out:
            out[row["iri"]] = row
            continue
        have = out[row["iri"]].setdefault("evidence", [])
        have += [e for e in row.get("evidence", []) if e not in have]
    return list(out.values())


def upsert(ctx, table: str, rows: list[dict], skipped: list[str]) -> list[str]:
    """dry_run, drop the rows it refuses and say why, then submit. Returns the rows as <table>/<iri>."""
    rows = merged(rows)
    for attempt in range(2):
        if not rows:
            return []
        params = {"class_iri": CLASSES[table], "rows": rows}
        try:
            plan = UpsertObjects().dry_run(ctx, params)
            break
        except Failed as e:
            refused = {m.group(1) for line in e.messages if (m := re.match(r"row (\S+): ", line))}
            if not refused or attempt:
                raise
            skipped += [f"{table}: {line}" for line in e.messages]
            rows = [r for r in rows if r["iri"] not in refused]
    UpsertObjects().submit(ctx, params, plan)
    return [f"{table}/{r['iri']}" for r in rows]


def highlight_and_register(ctx, paper, refs: list[Ref], skipped: list[str]) -> None:
    """Highlight each cited quote and value in the annotated copy and register the copy. Run again after more
    highlights, since a highlight passes when any registered copy has it."""
    marks, seen = [], set()
    for r in refs:
        key = (r.page, r.text, tuple(r.bbox))
        if key not in seen:
            seen.add(key)
            marks.append((r.page, r.text, paper.arxiv_id, r.bbox))
    if not marks:
        return
    dst = Path(ctx.root) / "annotated" / f"{paper.arxiv_id}.pdf"
    found = highlight(paper.pdf, dst, marks)
    skipped += [f"no highlight for {m[1]!r} on page {m[0]}" for m, ok in zip(marks, found) if not ok]
    RegisterMedia().submit(ctx, {"path": str(dst), "origin": f"highlights on {paper.arxiv_id}", "annotates": paper.sha256})


def write_rows(ctx, paper, facts: list[Fact]) -> list[str]:
    evidence = Evidence(paper.pdf)
    try:
        b = Builder(ctx, paper, Terms.from_bundle(ctx.root), evidence)
        b.paper_row()
        b.read(facts)
    finally:
        evidence.close()
    written: list[str] = []
    for table in ORDER:
        written += upsert(ctx, table, b.rows[table], b.skipped)
    highlight_and_register(ctx, paper, b.refs, b.skipped)
    for line in b.skipped:
        print(f"skipped: {line}", file=sys.stderr)
    return written
