"""Layout-aware PDF parsing for the ingest agent: each column read on its own, table rows kept as cells.

Why: kdb_tools.agent.pdf_chunks builds the prompt from page.extract_text(), which reads straight
across a two-column page. A table in one column comes out interleaved line by line with the
paragraph beside it, and two side-by-side tables are merged, so a number can end up under the
wrong row label. okf-ground does not catch that, because the number is on the page.

What this module gives you:

    parse_pdf(pdf)                 -> list[Page]: blocks of lines, every line made of cells with a bbox
    pdf_chunks(pdf, n)             -> the same (Chunk, prompt) pairs as kdb_tools.agent.pdf_chunks
    find_cells(pdf, page, value)   -> every table cell that holds value, each with its row label and
                                      column header, so equal values (two 94.5s) can be told apart
    check_usage(prompt, tokens)    -> raises PromptCut when the server saw far fewer tokens than we sent

Coordinates: bboxes are (x0, y0, x1, y1) in PDF points with the origin at the bottom left, the
same convention as kdb_tools.locate.find_quote. Pages count from 1.

How a page is read:
  1. Words come from pdfplumber, upright text only (the arXiv margin stamp is rotated and is dropped).
  2. Words are grouped into lines, and each line is cut into pieces at wide gaps. A piece is a cell.
  3. The gutter is the x-range near the page middle that the fewest words overlap. A line with a word
     in the gutter is a full-width line. Other lines are column lines, unless they are a table row that
     runs across both columns (several cells on both sides with no larger gap at the gutter).
  4. Runs of full-width lines are read as they stand. In a run of column lines the left column is read
     top to bottom, then the right column.
  5. Two or more lines made of two or more cells each are a table; its cells get a row label and a
     column header from the table around them.

It is a heuristic. Test it on a paper before you trust it, and see tests/test_parse.py.
"""

from __future__ import annotations

import functools
import re
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

import pdfplumber
from kdb_tools import guard
from kdb_tools.agent import Chunk

BBox = tuple[float, float, float, float]  # x0, y0, x1, y1 in PDF points, origin bottom left

CELL_GAP = 1.2  # a gap wider than this many font sizes starts a new cell
NUMBER_GAP = 0.5  # a gap this wide starts a new cell next to a number
LINE_TOLERANCE = 3.0  # words whose bottoms are this close (points) are on one line
MIN_PAIRED_LINES = 6  # fewer lines with text on both sides of the gutter: not a two-column page

NUMBER = re.compile(r"^[+\-–−]?\d[\d.,]*[%×*†‡↑↓]*$")
DASH = re.compile(r"^[–—−-]+$")


def is_number(text: str) -> bool:
    return bool(NUMBER.match(text) or DASH.match(text))


@dataclass
class Cell:
    text: str
    bbox: BBox
    page: int
    row_label: str = ""  # the first cell of its table row, when the row has one
    col_header: str = ""  # the header cells above it in its table, top to bottom
    context: str = ""  # the last two lines of text above its table, which often say which table it is


@dataclass
class Line:
    cells: list[Cell]
    column: str  # "full", "left" or "right"

    @property
    def text(self) -> str:
        return " ".join(c.text for c in self.cells)

    @property
    def bbox(self) -> BBox:
        return union(c.bbox for c in self.cells)


@dataclass
class Block:
    kind: str  # "text" or "table"
    column: str
    lines: list[Line]


@dataclass
class Page:
    number: int
    width: float
    height: float
    gutter: tuple[int, int] | None  # x-range between the columns, None on a one-column page
    blocks: list[Block] = field(default_factory=list)

    def text(self) -> str:
        """The page as the model reads it: columns one after another, table rows as `a | b | c`."""
        out = []
        for b in self.blocks:
            if b.kind == "table":
                rows = "\n".join(" | ".join(c.text for c in line.cells) for line in b.lines)
                out.append(f"[table]\n{rows}\n[/table]")
            else:
                out.append("\n".join(line.text for line in b.lines))
        return "\n".join(out)

    def cells(self) -> Iterator[Cell]:
        """The cells of the tables on this page."""
        for b in self.blocks:
            if b.kind == "table":
                for line in b.lines:
                    yield from line.cells


def union(boxes) -> BBox:
    boxes = list(boxes)
    return (min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes))


# ---------------------------------------------------------------------------------------------
# words, lines, pieces


@dataclass
class _Piece:
    words: list[dict]

    @property
    def text(self) -> str:
        return " ".join(w["text"] for w in self.words)

    @property
    def x0(self) -> float:
        return min(w["x0"] for w in self.words)

    @property
    def x1(self) -> float:
        return max(w["x1"] for w in self.words)

    @property
    def top(self) -> float:
        return min(w["top"] for w in self.words)

    @property
    def bottom(self) -> float:
        return max(w["bottom"] for w in self.words)


def _group_lines(words: list[dict]) -> list[list[dict]]:
    lines: list[dict] = []
    for w in sorted(words, key=lambda w: (w["bottom"], w["x0"])):
        if lines and abs(w["bottom"] - lines[-1]["ref"]) <= LINE_TOLERANCE:
            line = lines[-1]
            line["words"].append(w)
            line["ref"] += (w["bottom"] - line["ref"]) / len(line["words"])
        else:
            lines.append({"words": [w], "ref": w["bottom"]})
    return [sorted(line["words"], key=lambda w: w["x0"]) for line in lines]


def _gutter(words: list[dict], width: float) -> tuple[int, int] | None:
    """The widest x-range near the page middle that the fewest words overlap."""
    lo, hi = int(width * 0.35), int(width * 0.65)
    if hi <= lo:
        return None
    cover = [sum(1 for w in words if w["x0"] < x < w["x1"]) for x in range(lo, hi + 1)]
    best = min(cover)
    limit = best + max(3, 0.35 * best)  # full-width lines make the count wobble across the gutter
    runs, start = [], None
    for i, c in enumerate(cover + [limit + 1]):
        if c <= limit and start is None:
            start = i
        elif c > limit and start is not None:
            runs.append((start, i - 1))
            start = None
    a, b = max(runs, key=lambda r: r[1] - r[0])
    return None if b - a < 6 else (lo + a + 1, lo + b - 1)


def _pieces(words: list[dict], strip: tuple[int, int] | None) -> list[_Piece]:
    out, current = [], [words[0]]
    for a, b in zip(words, words[1:]):
        gap = b["x0"] - a["x1"]
        size = max(a["size"], b["size"])
        split = gap > CELL_GAP * size
        if not split and gap > NUMBER_GAP * size and (is_number(a["text"]) or is_number(b["text"])):
            split = True
        if not split and strip and a["x1"] <= strip[0] + 1 and b["x0"] >= strip[1] - 1:
            split = True  # the two sides of the gutter are never one piece
        if split:
            out.append(_Piece(current))
            current = []
        current.append(b)
    out.append(_Piece(current))
    return out


def _kind(words: list[dict], pieces: list[_Piece], strip: tuple[int, int] | None) -> str:
    """"full" for a line read across the page, "cols" for a line of two columns."""
    if strip is None:
        return "full"
    gl, gr = strip
    if any(w["x0"] < gr and w["x1"] > gl for w in words):
        return "full"
    left = [p for p in pieces if p.x1 <= gl + 1]
    right = [p for p in pieces if p.x0 >= gr - 1]
    if len(left) + len(right) != len(pieces) or not left or not right:
        return "cols"
    if len(left) == 1 and len(right) == 1:
        return "cols"
    if len(left) >= 2 and len(right) == 1:
        return "cols"  # a table in the left column beside a line of text
    if len(left) == 1:
        # cells on the right only: a right-column table beside text, or a full-width row with a short
        # label. A text line runs to the column edge; a label stops short of it.
        return "cols" if left[0].x1 >= gl - 18 else "full"
    # cells on both sides: two tables side by side, or one table across the page. Across the page the
    # gap at the gutter is no wider than the gaps between its other cells.
    gutter_gap = right[0].x0 - left[-1].x1
    others = [b.x0 - a.x1 for a, b in zip(pieces, pieces[1:]) if a is not left[-1]]
    return "cols" if gutter_gap >= 1.25 * max(others) else "full"


# ---------------------------------------------------------------------------------------------
# lines to blocks


def _cell(piece: _Piece, height: float, number: int) -> Cell:
    bbox = (round(piece.x0, 2), round(height - piece.bottom, 2), round(piece.x1, 2), round(height - piece.top, 2))
    return Cell(piece.text, bbox, number)


def _blocks(lines: list[Line], column: str) -> list[Block]:
    tabular = [len(line.cells) >= 2 for line in lines]
    filled = list(tabular)
    for i in range(1, len(lines) - 1):  # a short label that wraps onto a line of its own, between rows
        if not tabular[i] and tabular[i - 1] and tabular[i + 1] and len(lines[i].text) <= 60:
            filled[i] = True
    blocks, i = [], 0
    while i < len(lines):
        j = i
        while j < len(lines) and filled[j] == filled[i]:
            j += 1
        run = lines[i:j]
        table = filled[i] and len(run) >= 2
        blocks.append(Block("table" if table else "text", column, run))
        i = j
    merged: list[Block] = []
    for b in blocks:  # neighbouring text blocks are one block
        if merged and merged[-1].kind == "text" == b.kind:
            merged[-1].lines += b.lines
        else:
            merged.append(b)
    for i, b in enumerate(merged):
        if b.kind == "table":
            _label(b)
            above = merged[i - 1] if i and merged[i - 1].kind == "text" else None
            note = " ".join(line.text for line in above.lines[-2:]) if above else ""
            for line in b.lines:
                for cell in line.cells:
                    cell.context = note
    return merged


def _overlap(a: BBox, b: BBox) -> bool:
    shared = min(a[2], b[2]) - max(a[0], b[0])
    return shared > 0 and shared >= 0.3 * min(a[2] - a[0], b[2] - b[0])


def _label(block: Block) -> None:
    """Give each cell of a table its row label and its column header."""
    rows = block.lines
    edge = min(line.cells[0].bbox[0] for line in rows)
    for r, line in enumerate(rows):
        first = line.cells[0]
        has_label = len(line.cells) > 1 and not is_number(first.text)
        label = first.text if has_label else ""
        if has_label and r > 0 and len(rows[r - 1].cells) == 1 and not is_number(rows[r - 1].cells[0].text):
            label = f"{rows[r - 1].cells[0].text} {label}"  # a label that wrapped onto the line above
        for cell in line.cells:
            if cell is first and has_label:
                continue
            cell.row_label = label
            cell.col_header = _header(rows, r, cell, edge)
        if has_label:
            first.row_label = label


def _header(rows: list[Line], r: int, cell: Cell, edge: float) -> str:
    got: list[str] = []
    for k in range(r - 1, -1, -1):
        hit = [c for c in rows[k].cells if c.bbox[0] > edge + 3 and _overlap(c.bbox, cell.bbox)]
        words = [c.text for c in hit if not is_number(c.text)]
        if words:
            got.append(" ".join(words))
        elif hit:  # a data row
            if got:
                break
        elif got:
            break
    return " ".join(reversed(got))


def _on_page(w: dict, width: float, height: float) -> bool:
    return w["x0"] >= -1 and w["x1"] <= width + 1 and w["top"] >= -1 and w["bottom"] <= height + 1


def parse_page(page, number: int) -> Page:
    height = float(page.height)
    words = [
        w
        for w in page.extract_words(
            x_tolerance=1.5, y_tolerance=2, keep_blank_chars=False, use_text_flow=False, extra_attrs=["size", "upright"]
        )
        if w["upright"] and _on_page(w, float(page.width), height)  # text drawn outside the page is not visible
    ]
    if not words:
        return Page(number, float(page.width), height, None)
    strip = _gutter(words, float(page.width))
    lines = _group_lines(words)
    for attempt in range(2):
        pieces = [_pieces(line, strip) for line in lines]
        kinds = [_kind(line, pcs, strip) for line, pcs in zip(lines, pieces)]
        if strip is None:
            break
        paired = 0
        for line, pcs, kind in zip(lines, pieces, kinds):
            if kind == "cols" and any(p.x1 <= strip[0] + 1 for p in pcs) and any(p.x0 >= strip[1] - 1 for p in pcs):
                paired += 1
        if paired >= MIN_PAIRED_LINES:
            break
        strip = None  # not a two-column page: read it across
    for i in range(len(kinds)):  # a short run of column lines inside a full-width run is a table row
        if kinds[i] == "cols":
            j = i
            while j < len(kinds) and kinds[j] == "cols":
                j += 1
            if j - i <= 2 and i > 0 and j < len(kinds) and kinds[i - 1] == "full" and kinds[j] == "full":
                for k in range(i, j):
                    kinds[k] = "full"
    streams: list[tuple[str, list[Line]]] = []
    i = 0
    while i < len(lines):
        j = i
        while j < len(lines) and kinds[j] == kinds[i]:
            j += 1
        run = pieces[i:j]
        if kinds[i] == "full":
            streams.append(("full", [Line([_cell(p, height, number) for p in pcs], "full") for pcs in run]))
        else:
            gl = strip[0] + 1 if strip else page.width / 2
            for side, keep in (("left", lambda p: p.x1 <= gl), ("right", lambda p: not p.x1 <= gl)):
                side_lines = [[p for p in pcs if keep(p)] for pcs in run]
                streams.append((side, [Line([_cell(p, height, number) for p in pcs], side) for pcs in side_lines if pcs]))
        i = j
    out = Page(number, float(page.width), height, strip)
    for column, stream_lines in streams:
        out.blocks += _blocks(stream_lines, column)
    return out


@functools.lru_cache(maxsize=8)
def _parse(path: str, mtime: float) -> tuple[Page, ...]:
    with pdfplumber.open(path) as doc:
        return tuple(parse_page(p, n) for n, p in enumerate(doc.pages, 1))


def parse_pdf(pdf: Path) -> list[Page]:
    pdf = Path(pdf)
    return list(_parse(str(pdf.resolve()), pdf.stat().st_mtime))


def find_cells(pdf: Path, page: int, value: str) -> list[Cell]:
    """Every table cell on the page (counted from 1) whose text is value, with its row label and column header."""
    return [c for c in parse_pdf(pdf)[page - 1].cells() if c.text == value]


# ---------------------------------------------------------------------------------------------
# the drop-in for kdb_tools.agent.pdf_chunks, and the usage check


def pdf_chunks(pdf: Path, pages_per_chunk: int = 3) -> Iterator[tuple[Chunk, str]]:
    """Each run of pages_per_chunk pages with its prompt text, columns read one at a time."""
    pages = parse_pdf(pdf)
    for start in range(0, len(pages), pages_per_chunk):
        group = pages[start : start + pages_per_chunk]
        yield Chunk(Path(pdf), [p.number for p in group]), "\n".join(f"=== page {p.number} ===\n{p.text()}" for p in group)


class PromptCut(RuntimeError):
    pass


def check_usage(prompt: str, input_tokens: int, floor: float = 0.6) -> None:
    """Raise PromptCut when the server counted far fewer input tokens than the prompt should have.

    guard.estimate is a rough count of the prompt alone. The server also counts the instructions and
    the tool definitions, so its figure is normally higher. A figure well below the estimate means the
    prompt was cut on the way. Call it after every run with result.usage().input_tokens.
    """
    expected = guard.estimate(prompt)
    if input_tokens < floor * expected:
        raise PromptCut(f"the server counted {input_tokens} input tokens for a prompt of about {expected}: it was cut")
