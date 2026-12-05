"""ingest <pdf>: read one paper and add what it says to your lake.

What the starter does: it registers the PDF in the lake's media table with the RegisterMedia
action, so every row can cite it by its sha256. Then it reads the paper a few pages at a time with
the extraction agent from kdb-tools, whose output is your typed facts. Every fact is a
kdb_tools.agent.Quote, so the agent sends back any quote that is not on the page it names. Last,
it checks the rows you wrote with okf-validate and okf-ground.

What is yours: better instructions, how pages are chunked, table cells, ontology terms, aliases,
contested claims, and write_rows, which turns the facts into rows of the VLA tables.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import sys

from kdb_tools import guard
from kdb_tools.actions import Context
from kdb_tools.actions.objects import RegisterMedia
from kdb_tools.agent import Chunk, extraction_agent
from kdb_tools.media import sha256_of
from kdb_tools.tools import Checked, KdbTools
from pydantic_ai import Agent
from pydantic_ai.exceptions import ModelHTTPError, UnexpectedModelBehavior
from pydantic_ai.usage import UsageLimits

from kdbagent.facts import INSTRUCTIONS, ChunkFacts, Fact
from kdbagent.parse import check_usage, pdf_chunks
from kdbagent.write import term_guide, write_rows


@dataclass
class Paper:
    """The paper being ingested, as the lake knows it."""

    pdf: Path
    sha256: str  # its key in kdb.media; every MediaRef that cites the paper names it

    @property
    def arxiv_id(self) -> str:
        return self.pdf.stem  # the library keeps each paper as papers/<arxiv-id>.pdf


@dataclass
class Ingested:
    paper: Paper
    facts: list[Fact]
    rows: list[str]  # what write_rows wrote, each as <table>/<iri>
    checked: Checked = field(default_factory=Checked)  # okf-validate and okf-ground on those rows only


def make_agent(model, root: Path | None = None, settings: dict | None = None) -> Agent[Chunk, ChunkFacts]:
    """The chunk agent. Given the kDB root, it can also call find_quote, find_value, find_cell and check_pages
    from kdb-tools, so it can look a quote up before it answers instead of being sent back."""
    instructions = INSTRUCTIONS + ('\n' + term_guide(root) if root is not None else '')
    return extraction_agent(model, ChunkFacts, instructions, root=root, settings=settings, retries=5)


def extract(agent: Agent[Chunk, ChunkFacts], pdf: Path, pages: list[int], prompt: str) -> ChunkFacts:
    for attempt in range(3):
        try:
            result = agent.run_sync(prompt, deps=Chunk(pdf, pages), usage_limits=UsageLimits(request_limit=200))
            break
        except (UnexpectedModelBehavior, ModelHTTPError) as e:
            if attempt == 2:
                raise
            print(f"retrying pages {pages} after: {str(e)[:120]}", file=sys.stderr)
    check_usage(prompt, result.usage.input_tokens)  # a prompt the server cut short would give facts about a cut paper
    return result.output


def register(ctx: Context, pdf: Path, origin: str | None = None) -> Paper:
    """The PDF in kdb.media. Registering the same file again changes nothing."""
    pdf = Path(pdf).absolute()
    RegisterMedia().submit(ctx, {"path": str(pdf), "origin": origin or f"https://arxiv.org/abs/{pdf.stem}"})
    return Paper(pdf, sha256_of(pdf.read_bytes()))


def ingest(ctx: Context, pdf: Path, agent: Agent[Chunk, ChunkFacts], context: int, pages_per_chunk: int = 3,
           origin: str | None = None) -> Ingested:
    paper = register(ctx, pdf, origin)
    facts: list[Fact] = []
    for chunk, prompt in pdf_chunks(paper.pdf, pages_per_chunk):
        guard.check(prompt, context)
        facts += extract(agent, paper.pdf, chunk.pages, prompt).facts
    rows = write_rows(ctx, paper, facts)
    return Ingested(paper, facts, rows, check(ctx, rows))


def check(ctx: Context, rows: list[str]) -> Checked:
    """okf-validate and okf-ground on these rows only, so an error an earlier ingest left does not fail this one.

    Name each row <table>/<iri>: that is the path of every finding on it."""
    return KdbTools(ctx.root, ctx=ctx).check_pages(rows) if rows else Checked()
