"""Tests for kdbagent.write that need no lake: the ontology and the PDF are real, the lake is a fake.

They check what write_rows builds (rows, terms, evidence cells, what it skips) and what it sends
to the actions (order, rows, the highlighted copy). They do not run UpsertObjects against DuckLake;
`uv run kdb ingest` plus okf-validate and okf-ground do that.
"""

import shutil
from pathlib import Path
from types import SimpleNamespace

import pdfplumber
import pytest
from kdb_tools.actions import Failed
from kdb_tools.locate import inside

from kdbagent import write
from kdbagent.facts import Fact

ROOT = Path(__file__).resolve().parent.parent
PDF = ROOT / "kdb" / "papers" / "2502.19645.pdf"
pytestmark = pytest.mark.skipif(not PDF.exists(), reason="needs kdb/papers/2502.19645.pdf")
LONG_CTX = "Modified training dataset"
SHA = "ab" * 32
FIND = "Despite these successes, VLAs struggle with novel robot setups"
ROW = "OpenVLA-OFT (OpenVLA (fine-tuned) + PD&AC, Cont-L1) (ours)"


class FakeCon:
    def execute(self, sql, *a):
        return SimpleNamespace(fetchall=lambda: [])


class Fakes:
    """Stands in for the three lake calls write.py makes, and records what it was asked to write."""

    def __init__(self):
        self.CALLS, self.REFUSE = [], {}


stub = Fakes()  # the tests read what was written from here


@pytest.fixture(autouse=True)
def _fakes(monkeypatch):
    fakes = stub
    fakes.CALLS.clear()
    fakes.REFUSE.clear()

    class UpsertObjects:
        def dry_run(self, ctx, params):
            bad = [f"row {r['iri']}: refused" for r in params["rows"] if r["iri"] in fakes.REFUSE.get("iris", ())]
            if bad:
                raise Failed(bad)
            return "plan"

        def submit(self, ctx, params, plan):
            fakes.CALLS.append(("upsert", params["class_iri"], params["rows"]))

    class RegisterMedia:
        def submit(self, ctx, params):
            fakes.CALLS.append(("media", params))

    monkeypatch.setattr(write, "UpsertObjects", UpsertObjects)
    monkeypatch.setattr(write, "RegisterMedia", RegisterMedia)
    monkeypatch.setattr(write, "read_row", lambda ctx, table, iri: None)
    return fakes


def make_ctx(tmp_path):
    root = tmp_path / "kdb"
    root.mkdir()
    shutil.copytree(ROOT / "kdb" / "ontology", root / "ontology")
    return SimpleNamespace(root=root, iri_base="https://data.aegean.ai/vla/team-vpg/", rows={}, lake=SimpleNamespace(con=FakeCon()))


def paper():
    return SimpleNamespace(pdf=PDF, sha256=SHA, arxiv_id="2502.19645")


def result(**kw):
    base = dict(entity="OpenVLA-OFT", kind="result", sentence="s", quote=ROW, page=6, benchmark="LIBERO", suite="LIBERO-Long", task="long-horizon manipulation", embodiment="Franka Panda",
                metric="success rate", value="94.5", row_label=ROW, trials_reported=True, trials=500)
    base.update(kw)
    return Fact(**base)


def test_fact_asks_for_the_fields_its_kind_needs():
    with pytest.raises(ValueError, match="needs dataset, role"):
        Fact(entity="m", kind="trained_on", sentence="s", quote="q", page=1)
    with pytest.raises(ValueError, match="as printed"):
        result(value="n/a")
    with pytest.raises(ValueError, match="give trials"):
        result(trials=None)
    with pytest.raises(ValueError, match="trials_reported must be true"):
        result(trials_reported=False)
    Fact(entity="m", kind="model", sentence="s", quote="q", page=1)  # the starter's three fields still do


def test_terms_are_found_by_label_in_the_right_folder(tmp_path):
    root = make_ctx(tmp_path).root
    terms = write.Terms.from_bundle(root)
    assert terms.find("libero-long", "suite").endswith("/robotics/benchmarks/libero-long")
    assert terms.find("Franka Panda", "embodiment").endswith("/embodiments/franka-panda")
    assert terms.find("pretraining", "role").endswith("/roles/pretraining")
    assert terms.find("pretraining", "embodiment") is None
    assert terms.find("no such thing", "benchmark") is None
    assert "LIBERO" in write.term_guide(root)


def test_the_three_94_5_cells_are_told_apart(tmp_path):
    ev = write.Evidence(PDF)
    ctxs = [("Average SR (%)", "Original unfiltered"), ("Long SR (%)", LONG_CTX)]
    found = []
    for header, ctx in ctxs:
        ref, why = ev.cell(result(column_header=header, table_context=ctx))
        assert ref is not None, why
        found.append(ref.bbox)
    ref3, _ = ev.cell(result(row_label="+ PD&AC, Cont-L1 + Additional Inputs (wrist img, proprio)", column_header="LIBERO-Long SR (%)"))
    found.append(ref3.bbox)
    assert len({tuple(b) for b in found}) == 3
    # the same value with no way to tell them apart is refused, not guessed
    ref, why = ev.cell(result(row_label=None, column_header=None))
    assert ref is None and "name its row" in why
    ref, why = ev.cell(result(value="12345.6"))
    assert ref is None and "no table cell" in why
    ev.close()


def run(tmp_path, facts):
    ctx = make_ctx(tmp_path)
    return ctx, write.write_rows(ctx, paper(), facts)


def test_write_rows_builds_rows_in_table_order_with_grounded_evidence(tmp_path, capsys):
    facts = [
        Fact(entity="OpenVLA-OFT", kind="model", sentence="s", quote=FIND, page=1, aliases=["OFT"], model_class="vision-language-action model"),
        result(column_header="Long SR (%)", table_context=LONG_CTX),
        result(column_header="Average SR (%)", table_context="Original unfiltered"),
        result(benchmark="NoSuchBenchmark", column_header="Average SR (%)", table_context="Original unfiltered"),  # no term: skipped
        result(row_label=None, column_header=None, quote=FIND, page=1),  # stated in a sentence, so cited by its quote
    ]
    ctx, written = run(tmp_path, facts)
    tables = [c[1].rsplit("/", 1)[-1] for c in stub.CALLS if c[0] == "upsert"]
    assert tables == ["paper", "model", "result"]
    rows = {c[1].rsplit("/", 1)[-1]: c[2] for c in stub.CALLS if c[0] == "upsert"}
    assert rows["paper"][0]["media"] == SHA and rows["paper"][0]["arxiv_id"] == "2502.19645"
    assert "Fine-Tuning" in rows["paper"][0]["title"]
    model = rows["model"][0]
    assert model["title"] == "OpenVLA-OFT" and model["aliases"] == ["OFT"] and model["model_class"].endswith("vision-language-action-model")
    assert model["evidence"][0]["quote"] == FIND and model["evidence"][0]["sha256"] == SHA
    results = rows["result"]
    assert len(results) == 3 and len({r["iri"] for r in results}) == 3
    by_suite = {r.get("suite", "").rsplit("/", 1)[-1]: r for r in results if r["evidence"][0].get("value")}
    long_row = by_suite["libero-long"]
    assert long_row["value"] == 94.5 and long_row["trials"] == 500 and long_row["trials_reported"] is True
    assert long_row["benchmark"].endswith("/benchmarks/libero") and long_row["model"] == model["iri"]
    assert all(r["evidence"][0]["page"] and r["evidence"][0]["bbox"] for r in results)
    err = capsys.readouterr().err
    assert "NoSuchBenchmark" in err
    # the annotated copy is registered after the rows, as an annotation of the paper
    assert stub.CALLS[-1][0] == "media" and stub.CALLS[-1][1]["annotates"] == SHA


def test_each_highlight_lies_inside_the_bbox_it_was_cited_with(tmp_path):
    ctx, _ = run(tmp_path, [result(column_header="Long SR (%)", table_context=LONG_CTX)])
    ref = next(c[2] for c in stub.CALLS if c[0] == "upsert" and c[1].endswith("result"))[0]["evidence"][0]
    out = ctx.root / "annotated" / "2502.19645.pdf"
    from pypdf import PdfReader
    page = PdfReader(out).pages[5]
    rects = [[float(v) for v in a.get_object()["/Rect"]] for a in page.get("/Annots", []) if a.get_object().get("/Subtype") == "/Highlight"]
    assert any(inside(r, ref["bbox"]) for r in rects), (rects, ref["bbox"])


def test_a_row_the_action_refuses_is_dropped_and_reported(tmp_path, capsys):
    stub.REFUSE["iris"] = {"https://data.aegean.ai/vla/team-vpg/models/openvla-oft"}
    try:
        ctx, written = run(tmp_path, [Fact(entity="OpenVLA-OFT", kind="model", sentence="s", quote=FIND, page=1)])
    finally:
        stub.REFUSE.clear()
    assert not any(w.startswith("models/") for w in written)
    assert "refused" in capsys.readouterr().err


def test_a_quote_not_on_its_page_is_skipped(tmp_path, capsys):
    ctx, _ = run(tmp_path, [Fact(entity="X", kind="model", sentence="s", quote="this sentence is nowhere", page=1)])
    assert "not on the page" in capsys.readouterr().err


def test_a_result_without_all_four_conditions_is_not_written(tmp_path, capsys):
    run(tmp_path, [result(column_header="Long SR (%)", table_context=LONG_CTX, task=None)])
    assert "needs task" in capsys.readouterr().err
    assert not any(c[0] == "upsert" and c[1].endswith("result") for c in stub.CALLS)


def test_names_merge_by_okf_validates_rule_and_pi_keeps_its_slug(tmp_path):
    def model(name, aliases=()):
        return Fact(entity=name, kind="model", sentence="s", quote=FIND, page=1, aliases=list(aliases))
    run(tmp_path, [model("π 0"), model("π 0 + FAST", ["pi0-FAST"]), model("OpenVLA", ["OpenVLA model"]), model("OpenVLA model")])
    rows = {r["title"]: r for c in stub.CALLS if c[0] == "upsert" and c[1].endswith("/model") for r in c[2]}
    assert set(rows) == {"π 0", "π 0 + FAST", "OpenVLA"}
    assert rows["π 0"]["iri"].endswith("/models/pi-0") and rows["π 0 + FAST"]["iri"].endswith("/models/pi-0-fast")
    assert "OpenVLA model" in rows["OpenVLA"]["aliases"]
    names = [write.norm(n) for r in rows.values() for n in [r["title"], *r.get("aliases", [])]]
    assert len(names) == len(set(names))  # no name on two rows


def test_a_dataset_with_no_collection_term_and_its_trained_on_row_are_dropped(tmp_path, capsys):
    ok = Fact(entity="LIBERO-90", kind="dataset", sentence="s", quote=FIND, page=1, collection=["teleoperation"])
    bad = Fact(entity="ALOHA tasks", kind="dataset", sentence="s", quote=FIND, page=1)
    m = Fact(entity="OpenVLA-OFT", kind="model", sentence="s", quote=FIND, page=1)
    links = [Fact(entity="OpenVLA-OFT", kind="trained_on", sentence="s", quote=FIND, page=1, dataset=d, role="fine-tuning")
             for d in ("LIBERO-90", "ALOHA tasks", "LIBERO-90")]
    run(tmp_path, [ok, bad, m, *links])
    by = {c[1].rsplit("/", 1)[-1]: c[2] for c in stub.CALLS if c[0] == "upsert"}
    assert [r["title"] for r in by["dataset"]] == ["LIBERO-90"]
    assert len(by["trained-on"]) == 1  # the duplicate is one row, the ALOHA one is dropped
    assert "no collection term" in capsys.readouterr().err


def test_a_model_and_a_dataset_with_one_name_do_not_share_it(tmp_path, capsys):
    run(tmp_path, [Fact(entity="ALOHA", kind="model", sentence="s", quote=FIND, page=1),
                   Fact(entity="ALOHA", kind="dataset", sentence="s", quote=FIND, page=1, collection=["teleoperation"])])
    titles = [r["title"] for c in stub.CALLS if c[0] == "upsert" for r in c[2] if c[1].endswith(("/model", "/dataset"))]
    assert sorted(titles) == ["ALOHA", "ALOHA (dataset)"]
    assert "another row has this name" in capsys.readouterr().err


def test_a_name_that_is_the_papers_own_title_is_not_given_to_a_model(tmp_path):
    title = "Fine-Tuning Vision-Language-Action Models: Optimizing Speed and Success"
    run(tmp_path, [Fact(entity="OpenVLA-OFT", kind="model", sentence="s", quote=FIND, page=1, aliases=[title.replace(": ", " "), "OFT"])])
    model = next(r for c in stub.CALLS if c[0] == "upsert" and c[1].endswith("/model") for r in c[2])
    assert model["aliases"] == ["OFT"]