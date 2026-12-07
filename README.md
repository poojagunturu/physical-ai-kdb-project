# Physical AI kDB: team-vpg

A Pydantic AI agent that compiles a library of 31 vision-language-action (VLA) robotics papers into a grounded
kDB: the ontology lives as pages in `kdb/`, and every paper, model, dataset, training link, result and contested
claim is a row in a DuckLake lake whose evidence points at a highlighted region of a PDF. `kdb ask` answers
questions from the lake alone and cites that evidence for every sentence.

## Submissions and links

| | Link |
|---|---|
| Submission 1: lake export, 30 papers (`team-vpg-263`) | [Google Drive](https://drive.google.com/drive/folders/1SrRYr0s0p08k70T4pN3gyV7TSoOVU366?usp=drive_link) |
| Submission 2: lake export after ingesting 2510.13626 (`team-vpg-272`) | [Google Drive](https://drive.google.com/drive/folders/1vxouVKGP2bUZ6GDA0NUmlTwOY2PAZb1p?usp=drive_link) |
| Demo video (uncut) | [Video](https://drive.google.com/file/d/1_LbylhRdaqxCsuG-6ZKKwifbLo_ysWmO/view?usp=sharing) |
| Findings report and its sources | [`findings/`](findings/) |

### Findings ([`findings/`](findings/))

- [`findings/report.md`](findings/report.md): the findings report (at most two pages). It lists every row and page
  the ingest of LIBERO-Plus (arXiv 2510.13626) changed and why, every earlier claim the paper contradicts or
  supersedes with both sources, and every `contested` row written.
- [`findings/okf-diff.txt`](findings/okf-diff.txt): `okf-diff --snapshots` between the two submissions, one line
  per added or changed row.
- [`findings/contested.txt`](findings/contested.txt): the `contested` rows in the lake, each claim with the
  statements that dispute it.

## Setup

```bash
cp kdb.toml.example kdb.toml     # model server, context size and team; the API key stays in .env
uv sync
uv run pytest -q                 # a scripted model stands in for the server
```

The model is set in `kdb.toml` (`deepseek/deepseek-v4.1-flash-1017` through OpenRouter); the key is read from
the environment variable that `api_key_env` names, never from the file. `kdb` finds `kdb.toml` in the current
folder or the nearest one above it, so it runs from anywhere in the project.

To restore a submitted lake, see the project's restore instructions; each export folder holds the catalog, the
data files, every registered PDF and a `manifest.json` with the sha256 of each file.

## Command guide

Global options, before the command: `--config <path>` names `kdb.toml` (default: the nearest one in or above
the current folder), and `--kdb <path>` names the kDB bundle (default: the `kdb` folder next to `kdb.toml`).

### `kdb lake init --team <team>`

Makes the lake, seeds the core and VLA ontologies and binds each VLA class to its table. Running it again
changes nothing that is in place. `--team` (required) goes into every row's IRI: `team-vpg`.

### `kdb ingest <pdf>`

Adds one paper: registers the PDF, extracts facts three pages at a time, writes the paper, model, dataset,
training-link and result rows, highlights every quote and value in an annotated copy, runs `okf-validate` and
`okf-ground` on the rows it wrote, and then records what the paper disputes as `contested` rows.

| Option | Effect |
|---|---|
| `--origin <url>` | Where the PDF came from; default: its arXiv page. |
| `--no-contest` | Skip the contested-claims step; run it afterwards with `python -m kdbagent.contest`. |

```bash
uv run kdb ingest kdb/papers/2406.09246.pdf
```

### `kdb ask "<question>"`

Answers from the lake alone. Each sentence is a claim that names one row and the entries of that row's evidence
that support it; a claim whose row or entry does not exist, or whose numbers its evidence does not hold, is sent
back to the model. When the lake does not hold the answer, it says so and what is missing. Every answer is
recorded in the history.

| Option | Effect |
|---|---|
| `--show` | Renders each cited region from the registered annotated PDF (the yellow is the real highlight, the red box the cited bbox) into `show/<id>/` with an `index.html`, opened on a Mac. Each citation is marked highlighted or not. |
| `--save` | Files the answer as an `analyses` row (question, answer, the rows it drew on and copies of the cited evidence), checks it with `okf-validate` and `okf-ground`, and removes it again if a check fails. A refusal cannot be saved. |
| `--json` | Prints the answer as JSON (claims with row IRIs and evidence indexes). |
| `--no-open` | With `--show`, writes the page without opening it. |

```bash
uv run kdb ask "Compare OpenVLA and π0 on LIBERO-Long."
uv run kdb ask "Which earlier claims does LIBERO-Plus dispute?" --show --save
```

Output: each sentence with its citation numbers, then the sources (arXiv id, page, quote or table value, and
`<row>#evidence/<n>`), then `(history #<id>: lake snapshot …, kDB commit …, … tokens in)`.

Environment variables:

| Variable | Effect |
|---|---|
| `KDB_DEBUG=1` | Prints each tool call the model has to correct, and when it reaches its tool budget. |
| `KDB_TOOL_BUDGET=<n>` | Tool calls per question (default 8). Past it, the model answers with what it has read. |

The agent's tools are read-only: `search` (words over names, condition terms and quotes), `find_results` (by
model, benchmark or suite, task, embodiment, perturbation and metric, with narrower terms, and
`order="highest"`/`"lowest"`), `training` (training links by model, dataset and role), `list_terms`, `evidence`
(the quotes of one or several rows), `sql` (one SELECT), `query_objects` and `get_object`.

### `kdb history`

Lists earlier questions, newest first: id, time (UTC), the lake snapshot and kDB commit the answer read, the number
of claims (or `refused`), and `[saved]` for answers filed as analyses. The history is `history.sqlite` next to
`kdb.toml`; it keeps each answer, its citations (copies of the cited evidence), the model, the token counts, and
the kDB version (git commit, whether `kdb/` had uncommitted changes, and the lake snapshot).

| Form | Effect |
|---|---|
| `kdb history` | The 20 newest questions. |
| `kdb history --limit <n>` | The `n` newest. |
| `kdb history <id>` | One question in full: the answer as printed, its version and token counts, and its analyses row if saved. |
| `kdb history <id> --show` | Renders that answer's cited regions again, without asking the model. |
| `kdb history <id> --save` | Files that answer as an `analyses` row. |
| `--no-open` | With `--show`, writes the page without opening it. |

### `kdb export <folder>`

Writes the lake's latest snapshot into a new folder `team-vpg-<snapshot>` inside `<folder>`: the catalog, the data
files, every registered PDF and `manifest.json` with each file's sha256. Export into the synced copy of the
shared Drive folder.

```bash
uv run kdb export "<path to the synced shared Drive folder>"
```

### Maintenance modules

| Command | What it does |
|---|---|
| `uv run python -m kdbagent.contest <pdf> [--dry-run]` | Records what a just-ingested paper disputes in earlier papers as `contested` rows (`claim` → `disputed_by`, with copies of both pieces of evidence), checked and removed again if a check fails. `--dry-run` prints the disputes without writing. |
| `uv run python -m kdbagent.split <model row> [<arxiv-id>=<name> ...] [--apply]` | Splits a model row that ingest merged across papers (such as "Ours"): each paper's evidence, results and training links move to a model row of the given name (an existing one, or a new one). A paper given the row's own name stays on it. Without names it lists the papers; without `--apply` it prints the plan only. |
| `uv run python -m kdbagent.retitle` | Sets each paper row's title from its PDF. |
| `uv run python -m kdbagent.purge` | Deletes every row of results, training links, models and datasets this team wrote (asks first). |

### Checks

```bash
uv run okf-validate kdb      # the kDB and the lake's rows follow the ontology and the project rules
uv run okf-ground kdb        # every evidence entry's quote or value is at its bbox, with a highlight
uv run okf-diff kdb --lake-config kdb.toml --snapshots <before> <after>   # rows changed between snapshots
```

## Code

| File | Role |
|---|---|
| `kdbagent/cli.py` | The `kdb` command. |
| `kdbagent/parse.py`, `facts.py`, `write.py`, `ingest.py` | Ingest: PDF parsing with page positions, typed facts, rows and highlights, the ingest run. |
| `kdbagent/contest.py` | Contested claims after an ingest. |
| `kdbagent/ask.py`, `library.py` | The ask agent, its read-only search tools and its validator. |
| `kdbagent/citations.py`, `show.py`, `save.py`, `history.py` | Citations, `--show`, `--save` and the SQLite history. |
| `kdbagent/split.py`, `retitle.py`, `purge.py`, `lake.py` | Maintenance and lake setup. |
| `kdb/` | The kDB: ontologies, papers, annotated PDFs. |
| `findings/` | The findings report and its sources. |