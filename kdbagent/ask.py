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

from kdb_tools.actions import Context
from kdb_tools.tools import ToolInputError
from pydantic import BaseModel, Field
from pydantic_ai import Agent, ModelRetry, RunContext
from pydantic_ai.usage import UsageLimits

from kdbagent.library import AskTools, refs_of

INSTRUCTIONS = """\
You answer questions about vision-language-action (VLA) robot models using ONLY a lake of rows built from a \
library of papers: papers, models, datasets, trained_on (which model was trained on which dataset, in which \
role), results (a number a paper reports for a model under stated conditions: task, benchmark, suite, \
embodiment, perturbation, trials, metric), contested (a claim one paper disputes) and analyses. Never use \
what you know from elsewhere.

How to work:
1. Find candidate rows with search (words), find_results (conditions such as benchmark="LIBERO" or \
model="OpenVLA"; terms include their narrower terms) or training. Use list_terms to see the condition \
vocabulary, and sql for counts, maxima or joins. Prefer these to query_objects; keep limits small.
2. Before citing a row, read its supporting entries with evidence(iri). Cite only entries whose quote or \
value supports your sentence. A result's number is supported by the entry that holds that value.
3. Write each sentence of the answer as one claim: the sentence in your own words, the iri of ONE row, \
and the indexes of that row's evidence entries that support it. A sentence that needs two rows becomes two \
claims. State numbers exactly as the row holds them, with their conditions (benchmark, suite, embodiment, \
perturbation). Compare numbers only when their conditions match, and say so when they differ.
4. For a question about several papers or models, cite rows from each of them.
5. If the rows do not contain the answer, set answerable to false, give no claims, and say in note what is \
missing. Do not guess, and do not answer a different question. If the rows answer only part of the \
question, answer that part and say in note what is missing.
Be brief: a few claims are better than many.
"""


class Claim(BaseModel):
    text: str = Field(description="one sentence of the answer, in your own words")
    object: str = Field(description="the iri of the row the evidence is on")
    evidence: list[int] = Field(min_length=1, description="indexes into that row's evidence list, counted from 0")


class Answer(BaseModel):
    answerable: bool = Field(description="false when the rows do not contain the answer")
    claims: list[Claim] = Field(default_factory=list)
    note: str = Field(default="", description="when not answerable, or answerable in part, what is missing")


def _retry(fn):
    @functools.wraps(fn)
    def wrapped(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except ToolInputError as e:  # a call the model should correct: it gets the message
            raise ModelRetry(str(e)) from e
    return wrapped


def make_agent(model, settings: dict | None = None, retries: int = 2) -> Agent[AskTools, Answer]:
    agent = Agent(model, deps_type=AskTools, output_type=Answer, instructions=INSTRUCTIONS, retries=retries,
                  model_settings=settings or None)

    @agent.tool
    @_retry
    def list_classes(ctx: RunContext[AskTools]) -> list[dict]:
        """Every class with its status and the table that holds its rows."""
        return ctx.deps.list_classes()

    @agent.tool
    @_retry
    def tables(ctx: RunContext[AskTools]) -> dict[str, list[str]]:
        """Each table of rows with its columns, for writing sql."""
        return ctx.deps.table_columns()

    @agent.tool
    @_retry
    def search(ctx: RunContext[AskTools], text: str, table: str | None = None, limit: int = 15) -> dict:
        """Rows whose names, aliases, condition terms or evidence quotes hold the words of text, best first.
        table limits it to one table, such as models, datasets or results."""
        return ctx.deps.library.search(text, table, limit)

    @agent.tool
    @_retry
    def find_results(ctx: RunContext[AskTools], model: str | None = None, benchmark: str | None = None,
                     task: str | None = None, embodiment: str | None = None, perturbation: str | None = None,
                     metric: str | None = None, limit: int = 40) -> dict:
        """Results under the given conditions; give names or labels, such as model="OpenVLA",
        benchmark="LIBERO-Long", perturbation="camera viewpoint". A term includes its narrower terms, and a
        benchmark matches the benchmark or the suite."""
        return ctx.deps.library.find_results(model, benchmark, task, embodiment, perturbation, metric, limit)

    @agent.tool
    @_retry
    def training(ctx: RunContext[AskTools], model: str | None = None, dataset: str | None = None,
                 role: str | None = None, limit: int = 40) -> dict:
        """Training links: which model was trained on which dataset and in which role, such as pretraining or
        fine-tuning (a role includes its narrower roles)."""
        return ctx.deps.library.training(model, dataset, role, limit)

    @agent.tool
    @_retry
    def list_terms(ctx: RunContext[AskTools], kind: str) -> list[dict]:
        """The ontology terms of one kind: benchmarks, tasks, embodiments, perturbations, models, roles or
        collection, with their other labels and broader terms."""
        return ctx.deps.library.list_terms(kind)

    @agent.tool
    @_retry
    def evidence(ctx: RunContext[AskTools], iri: str, indexes: list[int] | None = None, limit: int = 10) -> dict:
        """A row and the entries of its evidence: index, paper, page and the quote or table value. Read these
        before citing; give indexes to read only some."""
        return ctx.deps.library.evidence(iri, indexes, limit)

    @agent.tool
    @_retry
    def sql(ctx: RunContext[AskTools], query: str, limit: int = 50) -> dict:
        """One read-only SELECT over the tables (see tables). Columns that hold terms or rows hold IRIs."""
        return ctx.deps.sql(query, limit)

    @agent.tool
    @_retry
    def query_objects(ctx: RunContext[AskTools], class_iri: str, where: dict[str, str] | None = None,
                      limit: int = 20) -> dict:
        """Rows of a class's table whose columns equal the given values, compared as text."""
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
        if iri not in lib.rows:
            return None
        table, row = lib.rows[iri]
        return lib.compact(table, row)

    @agent.output_validator
    def claims_cite_real_evidence(ctx: RunContext[AskTools], answer: Answer) -> Answer:
        if answer.answerable and not answer.claims:
            raise ModelRetry("an answer needs claims; if the rows do not hold the answer, set answerable to false")
        if not answer.answerable and answer.claims:
            raise ModelRetry("a refusal makes no claims: set answerable to false with no claims and say what is "
                             "missing in note, or set answerable to true")
        for c in answer.claims:
            if not c.text.strip():
                raise ModelRetry("every claim needs its sentence in text")
            row = ctx.deps.get_object(c.object)
            if row is None:
                raise ModelRetry(f"claim cites the row {c.object}, which does not exist")
            entries = refs_of(row.get("evidence"))
            unknown = [f"evidence[{i}]" for i in c.evidence if not 0 <= i < len(entries)]
            if unknown:
                raise ModelRetry(f"{c.object} has no {', '.join(unknown)}; it has {len(entries)} evidence entries")
        return answer

    return agent


def answer(agent: Agent[AskTools, Answer], ctx: Context, question: str, usage: dict | None = None,
           tools: AskTools | None = None) -> Answer:
    """Run the agent on the question. usage, when given, receives the token counts for the history;
    tools, when given, is reused, so the caller can read its Library afterwards."""
    deps = tools or AskTools(ctx.root, ctx=ctx)
    result = agent.run_sync(question, deps=deps, usage_limits=UsageLimits(request_limit=40))
    if usage is not None:
        u = result.usage() if callable(result.usage) else result.usage
        usage.update(input_tokens=getattr(u, "input_tokens", None), output_tokens=getattr(u, "output_tokens", None),
                     requests=getattr(u, "requests", None))
    return result.output
