"""ask "<question>": answer from your lake alone, citing evidence for every sentence.

The agent reads the rows of the VLA tables through read-only tools: the starter's list_classes,
query_objects and get_object, and searches that keep results small: search (words over names,
terms and quotes), find_results (by condition terms, with narrower terms), training (training
links), list_terms, evidence (the quotes of one row, only when asked) and sql (one SELECT). Every
row it sees is compact: labels in place of IRIs, and its evidence as a count and the papers.

Each claim of the answer names a row and the entries of that row's evidence that support it. The
validator sends back a claim whose row or evidence entry does not exist, an answer with no claims,
and a refusal that makes claims. The agent cannot write: it has no action tools.
"""

from __future__ import annotations

import functools
import json
import re
import os
import sys

from kdb_tools.actions import Context
from kdb_tools.tools import ToolInputError
from pydantic import BaseModel, Field
from pydantic_ai import Agent, ModelRetry, RunContext
from pydantic_ai.usage import UsageLimits

from kdbagent.library import LAKE, AskTools, refs_of

INSTRUCTIONS = """\
You answer questions about vision-language-action (VLA) robot models using ONLY a lake of rows built from a \
library of papers: papers, models, datasets, trained_on (which model was trained on which dataset, in which \
role), results (a number a paper reports for a model under stated conditions: task, benchmark, suite, \
embodiment, perturbation, trials, metric), contested (a claim one paper disputes) and analyses. Never use \
what you know from elsewhere.

How to work:
1. Find candidate rows with search (words), find_results (conditions such as benchmark="LIBERO" or \
model="OpenVLA"; terms include their narrower terms) or training. Use list_terms to see the condition \
vocabulary. For the highest or lowest result, use find_results with order and a small limit. Use sql for \
counts and joins. Prefer these to query_objects.
2. Before citing a row, read its supporting entries with evidence(iri). Cite only entries whose quote or \
value supports your sentence. Every number in a sentence must be in the entries it cites (or be the row's \
own value or trials): one result row per number. Counts of rows and differences you work out cannot be \
cited, so leave them out.
3. Write each sentence of the answer as one claim: the sentence in your own words, the iri of ONE row, \
and the indexes of that row's evidence entries that support it. A sentence that needs two rows becomes two \
claims. State numbers exactly as the row holds them, with their conditions (benchmark, suite, embodiment, \
perturbation). Compare numbers only when their conditions match, and say so when they differ.
4. For a question about several papers or models, cite rows from each of them.
5. If the rows do not contain the answer, set answerable to false, give no claims, and say in note what is \
missing. Do not guess, and do not answer a different question. If the rows answer only part of the \
question, answer that part and say in note what is missing. The note says what is missing; it states no \
facts or numbers of its own. For a question with many matching rows (which models, what results), give \
one claim per model, each with one representative result, covering as many models and papers as you can; \
never several claims about the same model. find_results with a small limit per model is the cheap way.

Budget: you have at most {budget} tool calls, and most questions need 3 to 6. Read the evidence of several rows \
in one evidence call. If two searches find nothing that answers the question, stop searching: the lake does \
not hold it. Answer only what was asked, in a few claims.
"""


class Claim(BaseModel):
    text: str = Field(description="one sentence of the answer, in your own words")
    object: str = Field(description="the iri of the row the evidence is on")
    evidence: list[int] = Field(min_length=1, description="indexes into that row's evidence list, counted from 0")


class Answer(BaseModel):
    answerable: bool = Field(description="false when the rows do not contain the answer")
    claims: list[Claim] = Field(default_factory=list)
    note: str = Field(default="", description="when not answerable, or answerable in part, what is missing")


def _unjson(value):
    """A list the model sent as JSON text, as the list; anything else as it came."""
    if isinstance(value, str) and value.strip().startswith("["):
        try:
            parsed = json.loads(value)
        except ValueError:
            return value
        return parsed if isinstance(parsed, list) else value
    return value


NUM = re.compile(r"\d+(?:[.,]\d+)*")

def numbers(text: str) -> list[float]:
    """The numbers a sentence states: not those inside names (RT-1, Llama-2, 7B, 3D-VLA, π0) or arXiv ids."""
    out = []
    for m in NUM.finditer(text):
        s, a, b = m.group(0), m.start(), m.end()
        before = text[a - 1] if a else " "
        before2 = text[a - 2] if a > 1 else " "
        after = text[b] if b < len(text) else " "
        if before.isalpha() or after.isalpha() or (before in "-_" and before2.isalpha()):
            continue
        if re.fullmatch(r"\d{4}\.\d{4,5}", s):
            continue
        try:
            out.append(float(s.replace(",", "")))
        except ValueError:
            continue
    return out

def supported(n: float, support: set[float]) -> bool:
    return any(abs(n - x) < 1e-6 or abs(n - x * 100) < 0.051 or abs(n * 100 - x) < 0.051 for x in support)


def unsupported_numbers(text: str, row: dict, entries: list[dict]) -> list[float]:
    """The numbers of a claim that neither its cited entries nor its row's value or trials hold."""
    support = set()
    for e in entries:
        for key in ("quote", "value", "cell"):
            support.update(numbers(str(e.get(key) or "")))
    for key in ("value", "trials"):
        if isinstance(row.get(key), (int, float)) and not isinstance(row.get(key), bool):
            support.add(float(row[key]))
    return [n for n in numbers(text) if not supported(n, support)]


TOOL_BUDGET = int(os.environ.get("KDB_TOOL_BUDGET", "8"))  # tool calls per question


def _retry(fn):
    """A call the model should correct comes back as {"error": ...}, a normal result, so it sees what was
    wrong without spending one of the tool's retries: these tools only read, and a run that hits the
    retry limit on a lookup loses the whole answer. The request limit in answer() still stops loops."""
    @functools.wraps(fn)
    def wrapped(*args, **kwargs):
        deps = args[0].deps
        deps.calls = getattr(deps, "calls", 0) + 1
        if deps.calls > TOOL_BUDGET:  # a soft stop: the model answers with what it has, the run is not lost
            if os.environ.get("KDB_DEBUG"):
                print(f"[tool {fn.__name__}] over the budget of {TOOL_BUDGET} calls", file=sys.stderr)
            return {"error": f"the budget of {TOOL_BUDGET} tool calls is used up: give your answer now from what "
                             "you have read; if that does not answer the question, refuse and say in note what is missing"}
        try:
            with LAKE:  # one tool at a time on the lake's connection
                return fn(*args, **kwargs)
        except ToolInputError as e:
            if os.environ.get("KDB_DEBUG"):  # KDB_DEBUG=1 kdb ask ...: see each corrected call
                print(f"[tool {fn.__name__}] {kwargs} -> {e}", file=sys.stderr)
            return {"error": str(e), "next": "correct the call and try again"}
    return wrapped


def make_agent(model, settings: dict | None = None, retries: int = 3) -> Agent[AskTools, Answer]:
    agent = Agent(model, deps_type=AskTools, output_type=Answer,
                  instructions=INSTRUCTIONS.replace("{budget}", str(TOOL_BUDGET)), retries=retries,
                  model_settings=settings or None)

    @agent.tool
    @_retry
    def search(ctx: RunContext[AskTools], text: str, table: str | None = None, limit: int = 10) -> dict:
        """Rows whose names, aliases, condition terms or evidence quotes hold the words of text, best first.
        table limits it to one table, such as models, datasets or results."""
        return ctx.deps.library.search(text, table, limit)

    @agent.tool
    @_retry
    def find_results(ctx: RunContext[AskTools], model: str | None = None, benchmark: str | None = None,
                     task: str | None = None, embodiment: str | None = None, perturbation: str | None = None,
                     metric: str | None = None, order: str | None = None, limit: int = 20) -> dict:
        """Results under the given conditions; give names or labels, such as model="OpenVLA",
        benchmark="LIBERO-Long", perturbation="camera viewpoint". A term includes its narrower terms, and a
        benchmark matches the benchmark or the suite. order="highest" or "lowest" sorts by value, for the
        best or worst result: then a small limit, such as 5, is enough."""
        return ctx.deps.library.find_results(model, benchmark, task, embodiment, perturbation, metric, order, limit)

    @agent.tool
    @_retry
    def training(ctx: RunContext[AskTools], model: str | None = None, dataset: str | None = None,
                 role: str | None = None, limit: int = 20) -> dict:
        """Training links: which model was trained on which dataset and in which role, such as pretraining or
        fine-tuning (a role includes its narrower roles)."""
        return ctx.deps.library.training(model, dataset, role, limit)

    @agent.tool
    @_retry
    def list_terms(ctx: RunContext[AskTools], kind: str) -> list[dict] | dict:
        """The ontology terms of one kind: benchmarks, tasks, embodiments, perturbations, models, roles or
        collection, with their other labels and broader terms."""
        return ctx.deps.library.list_terms(kind)

    @agent.tool
    @_retry
    def evidence(ctx: RunContext[AskTools], iri: str | list[str], indexes: list[int] | int | str | None = None,
                 limit: int = 6) -> dict:
        """A row and the entries of its evidence: index, paper, page and the quote or table value. Read these
        before citing; give indexes to read only some. iri may be a list, to read several rows at once."""
        lib = ctx.deps.library
        iri, indexes = _unjson(iri), _unjson(indexes)  # a list sent as JSON text: '["...", "..."]'
        if isinstance(iri, list) and len(iri) == 1:
            iri = iri[0]
        if isinstance(indexes, int):
            indexes = [indexes]
        if isinstance(iri, list):
            out = []
            for one in iri[:12]:
                try:
                    out.append(lib.evidence(one, indexes, limit))
                except ToolInputError as e:
                    out.append({"iri": one, "error": str(e)})
            return {"rows": out, **({"note": f"{len(iri) - 12} more rows not read"} if len(iri) > 12 else {})}
        return lib.evidence(iri, indexes, limit)

    @agent.tool
    @_retry
    def sql(ctx: RunContext[AskTools], query: str, limit: int = 50) -> dict:
        """One read-only SELECT, for counts, maxima and joins. Tables (each with iri, title, evidence): papers;
        models(aliases, description, model_class); datasets(aliases, collection); trained_on(model, dataset, role);
        results(model, task, benchmark, suite, embodiment, perturbation, trials, metric, value). Columns that
        name terms or rows hold IRIs, so join on iri or filter with search and find_results first."""
        return ctx.deps.sql(query, limit)

    @agent.tool
    @_retry
    def query_objects(ctx: RunContext[AskTools], class_iri: str, where: dict[str, str] | None = None,
                      limit: int = 20) -> dict:
        """Rows of a class's table whose columns equal the given values, compared as text. class_iri is
        https://kdb.aegean.ai/vla/classes/ followed by paper, model, dataset, trained-on, result or analysis."""
        lib = ctx.deps.library
        rows = ctx.deps.query_objects(class_iri, where, min(limit, 200) + 1)
        table = lib.rows[rows[0]["iri"]][0] if rows and rows[0]["iri"] in lib.rows else "?"
        out = {"rows": [lib.compact(table, r) for r in rows[:limit]]}
        if len(rows) > limit:
            out["note"] = "more rows match; narrow where or raise limit"
        return out

    @agent.tool
    @_retry
    def get_object(ctx: RunContext[AskTools], iri: str) -> dict | None:
        """The row with this iri, compact, or null. Read its quotes with evidence."""
        lib = ctx.deps.library
        try:
            iri, _ = lib.find_row(iri)
        except ToolInputError:
            return None
        table, row = lib.rows[iri]
        return lib.compact(table, row)

    @agent.output_validator
    def claims_cite_real_evidence(ctx: RunContext[AskTools], answer: Answer) -> Answer:
        with LAKE:
            return _check_claims(ctx, answer)

    def _check_claims(ctx: RunContext[AskTools], answer: Answer) -> Answer:
        if answer.answerable and not answer.claims:
            raise ModelRetry("an answer needs claims; if the rows do not hold the answer, set answerable to false")
        if not answer.answerable and answer.claims:
            raise ModelRetry("a refusal makes no claims: set answerable to false with no claims and say what is "
                             "missing in note, or set answerable to true")
        for c in answer.claims:
            if not c.text.strip():
                raise ModelRetry("every claim needs its sentence in text")
            try:  # the iri with #evidence/<n>, a trailing slash or a title: cite the row's own iri
                c.object, _ = ctx.deps.library.find_row(c.object)
            except ToolInputError as e:
                raise ModelRetry(f"claim cites the row {c.object}, which does not exist: {e}") from e
            row = ctx.deps.get_object(c.object)
            if row is None:
                raise ModelRetry(f"claim cites the row {c.object}, which does not exist")
            entries = refs_of(row.get("evidence"))
            unknown = [f"evidence[{i}]" for i in c.evidence if not 0 <= i < len(entries)]
            if unknown:
                raise ModelRetry(f"{c.object} has no {', '.join(unknown)}; it has {len(entries)} evidence entries")
        # a claim whose numbers its evidence does not hold scores zero: send it back, or on the last try drop it
        bad = []
        for i, c in enumerate(answer.claims):
            row = ctx.deps.get_object(c.object) or {}
            entries = refs_of(row.get("evidence"))
            missing = unsupported_numbers(c.text, row, [entries[j] for j in c.evidence])
            if missing:
                bad.append((i, missing))
        if bad and ctx.retry < retries - 1:
            lines = [f"claim {i} states {', '.join(f'{n:g}' for n in m)}, which its cited entries do not hold"
                     for i, m in bad]
            raise ModelRetry("; ".join(lines) + ". Cite the entries (or result rows) that hold each number, one claim "
                             "per row, or leave the number out; counts and differences you worked out cannot be cited.")
        if bad:
            drop = {i for i, _ in bad}
            answer.claims = [c for i, c in enumerate(answer.claims) if i not in drop]
            answer.note = (answer.note + " " if answer.note else "") + \
                f"{len(drop)} claim(s) were left out because their evidence did not hold their numbers."
            if not answer.claims:
                answer.answerable = False
        return answer

    return agent


def answer(agent: Agent[AskTools, Answer], ctx: Context, question: str, usage: dict | None = None,
           tools: AskTools | None = None) -> Answer:
    """Run the agent on the question. usage, when given, receives the token counts for the history;
    tools, when given, is reused, so the caller can read its Library afterwards."""
    deps = tools or AskTools(ctx.root, ctx=ctx)
    result = agent.run_sync(question, deps=deps, usage_limits=UsageLimits(request_limit=16))
    if usage is not None:
        u = result.usage() if callable(result.usage) else result.usage
        usage.update(input_tokens=getattr(u, "input_tokens", None), output_tokens=getattr(u, "output_tokens", None),
                     requests=getattr(u, "requests", None))
    return result.output