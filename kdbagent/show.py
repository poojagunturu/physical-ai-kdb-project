"""ask --show: each cited region of an answer as a picture, with its highlight.

For every citation it takes the annotated copies registered for the cited PDF (the media rows that
annotate it, the same copies okf-ground reads, fetched by sha256 and checked against it), picks the
copy whose highlight on that page matches the bbox (IoU >= 0.5, okf-ground's test), renders that
page with its annotations, crops a band around the bbox and outlines the bbox in red. The yellow is
the highlight in the PDF itself; a missing one is reported, never painted in.

The pictures and an index.html that lists them with the answer go to show/<question id>/ beside
kdb.toml, and on a Mac the page is opened.
"""

from __future__ import annotations

import html
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

import pypdfium2 as pdfium
from kdb_tools import ground as G
from kdb_tools import media as M
from kdb_tools.actions import Context
from PIL import ImageDraw

from kdbagent.citations import Citation

SCALE = 2.0  # pixels per PDF point
BAND = 36  # PDF points shown above and below the bbox


@dataclass
class Shown:
    citation: Citation
    image: Path | None
    highlighted: bool
    problem: str = ""


def highlighted_copy(ctx: Context, media: G.Media, lib: G.Library, sha: str, page: int, bbox: list[float]):
    """The local path of an annotated copy with a highlight matching the bbox, or (a copy without one, False)."""
    fallback = None
    for row in M.annotated_copies(ctx.lake, sha):
        path = media.file(row["sha256"])
        paper = lib.get(path) if isinstance(path, Path) else None
        if paper is None or page > paper.pages:
            continue
        fallback = fallback or path
        if any(G.iou(bbox, h) >= G.MIN_IOU for h in paper.highlights(page)):
            return path, True
    return fallback, False


def crop(pdf: Path, page_no: int, bbox: list[float], out: Path) -> None:
    """Render the page with its annotations and save the band around bbox, the bbox outlined."""
    doc = pdfium.PdfDocument(str(pdf))
    try:
        page = doc[page_no - 1]
        width, height = page.get_size()
        image = page.render(scale=SCALE, draw_annots=True).to_pil().convert("RGB")
    finally:
        doc.close()
    x0, y0, x1, y1 = bbox  # PDF points from the bottom left; the image is from the top left
    box = [x0 * SCALE, (height - y1) * SCALE, x1 * SCALE, (height - y0) * SCALE]
    ImageDraw.Draw(image).rectangle([box[0] - 3, box[1] - 3, box[2] + 3, box[3] + 3], outline=(220, 30, 30), width=3)
    top, bottom = max(0, box[1] - BAND * SCALE), min(image.height, box[3] + BAND * SCALE)
    image.crop((0, int(top), int(width * SCALE), int(bottom))).save(out)


def show(ctx: Context, cites: list[Citation], folder: Path) -> list[Shown]:
    folder.mkdir(parents=True, exist_ok=True)
    out: list[Shown] = []
    done: set[int] = set()
    with tempfile.TemporaryDirectory(prefix="kdb-show-") as tmp:
        media, lib = G.Media(ctx.lake, ctx.store, Path(tmp)), G.Library()
        try:
            for c in cites:
                if c.n in done:
                    continue
                done.add(c.n)
                sha, page, bbox = c.ref.get("sha256"), c.ref.get("page"), c.ref.get("bbox")
                if not (sha and page and bbox):
                    out.append(Shown(c, None, False, "this entry has no page and bbox to show"))
                    continue
                path, ok = highlighted_copy(ctx, media, lib, sha, page, bbox)
                problem = "" if ok else "no annotated copy has a highlight that matches this bbox"
                if path is None:  # no annotated copy at all: show the paper itself
                    original = media.file(sha)
                    if isinstance(original, str):
                        out.append(Shown(c, None, False, original))
                        continue
                    path, problem = original, "the paper has no registered annotated copy"
                image = folder / f"{c.n:02d}-{c.paper}-p{page}.png"
                crop(path, page, bbox, image)
                out.append(Shown(c, image, ok, problem))
        finally:
            lib.close()
    return out


def write_page(folder: Path, printed: str, shown: list[Shown]) -> Path:
    parts = [f"<!DOCTYPE html><meta charset='utf-8'><title>kdb ask</title>",
             "<style>body{font:15px/1.5 -apple-system,system-ui,sans-serif;max-width:1000px;margin:2em auto;padding:0 1em}"
             "pre{white-space:pre-wrap;background:#f6f6f4;padding:1em;border-radius:6px}"
             "img{max-width:100%;border:1px solid #ccc}.bad{color:#b00}.ok{color:#070}</style>",
             f"<pre>{html.escape(printed)}</pre>"]
    for s in shown:
        c = s.citation
        state = "<span class=ok>highlight matches the bbox</span>" if s.highlighted else \
            f"<span class=bad>{html.escape(s.problem)}</span>"
        parts.append(f"<h3>[{c.n}] arXiv {html.escape(c.paper)}, page {c.page}</h3>"
                     f"<p>&ldquo;{html.escape(c.text)}&rdquo;<br><small>{html.escape(c.object)}#evidence/{c.index}"
                     f" &middot; {state}</small></p>")
        if s.image:
            parts.append(f"<img src='{html.escape(s.image.name)}' alt='cited region'>")
    page = folder / "index.html"
    page.write_text("\n".join(parts), encoding="utf-8")
    return page


def report(shown: list[Shown], page: Path) -> str:
    lines = []
    for s in shown:
        mark = "highlighted" if s.highlighted else f"NOT OK: {s.problem}"
        lines.append(f"[{s.citation.n}] {s.image or '-'}  ({mark})")
    lines.append(f"open {page}")
    return "\n".join(lines)


def open_page(page: Path) -> None:
    if sys.platform == "darwin":
        subprocess.run(["open", str(page)], check=False)
