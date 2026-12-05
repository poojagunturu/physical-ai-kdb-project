"""Tests for kdbagent.parse on OpenVLA-OFT (arXiv 2502.19645), a known problem paper.

Page 6 has two full-width tables, then Table II in the left column with body text beside it, and the
value 94.5 three times: the Average of the unfiltered row in Table I, the Long of the filtered row in
Table I, and the last row of Table II. A parser that reads straight across the page, or that finds a
value without its row and column, cannot tell them apart.
"""

from pathlib import Path

import pytest

from kdbagent import parse

PAPER = Path(__file__).resolve().parent.parent / "kdb" / "papers" / "2502.19645.pdf"
pytestmark = pytest.mark.skipif(not PAPER.exists(), reason="needs kdb/papers/2502.19645.pdf")


def test_the_three_94_5_cells_are_told_apart():
    cells = parse.find_cells(PAPER, 6, "94.5")
    assert len(cells) == 3
    by_header = {c.col_header: c for c in cells}
    assert set(by_header) == {"Average SR (%)", "Long SR (%)", "LIBERO-Long SR (%)"}
    assert "OpenVLA-OFT" in by_header["Average SR (%)"].row_label
    assert "OpenVLA-OFT" in by_header["Long SR (%)"].row_label
    assert "Additional Inputs" in by_header["LIBERO-Long SR (%)"].row_label


def test_bboxes_are_in_pdf_points_with_the_origin_at_the_bottom_left():
    cells = {c.col_header: c for c in parse.find_cells(PAPER, 6, "94.5")}
    average, long_, table2 = (cells[k].bbox for k in ("Average SR (%)", "Long SR (%)", "LIBERO-Long SR (%)"))
    # higher on the page means a larger y: the unfiltered table, then the filtered one, then Table II
    assert average[1] > long_[1] > table2[1]
    page = parse.parse_pdf(PAPER)[5]
    for x0, y0, x1, y1 in (average, long_, table2):
        assert 0 <= x0 < x1 <= page.width and 0 <= y0 < y1 <= page.height


def test_table_ii_is_not_merged_with_the_paragraph_beside_it():
    text = parse.parse_pdf(PAPER)[5].text()
    assert "+ PD&AC | 108.8 | 0.0735 | 86.5" in text
    assert "T train = 50, T test = 10 | 19.3 | 0.4145 | 91.0" in text
    assert "| throughput" not in text  # that word is in the right-hand paragraph


def test_the_left_column_is_read_before_the_right_one():
    text = parse.parse_pdf(PAPER)[5].text()
    assert text.index("wrist camera image and robot state.") < text.index("Results in Table II show")


def test_every_cell_of_the_paper_is_inside_its_page():
    for page in parse.parse_pdf(PAPER):
        for c in page.cells():
            x0, y0, x1, y1 = c.bbox
            assert -1 <= x0 < x1 <= page.width + 1 and -1 <= y0 < y1 <= page.height + 1, (page.number, c)


def test_pdf_chunks_matches_the_shape_ingest_expects():
    chunks = list(parse.pdf_chunks(PAPER, 3))
    assert len(chunks) == 8  # 24 pages, 3 at a time
    chunk, prompt = chunks[1]
    assert chunk.pages == [4, 5, 6]
    assert "=== page 4 ===" in prompt and "=== page 6 ===" in prompt and "=== page 7 ===" not in prompt


def test_check_usage_flags_a_cut_prompt_and_not_a_normal_one():
    prompt = "x" * 3500  # about 1000 tokens
    parse.check_usage(prompt, 1200)  # the server also counts instructions and tools
    with pytest.raises(parse.PromptCut):
        parse.check_usage(prompt, 300)
