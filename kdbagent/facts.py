"""The facts the extraction agent returns for one chunk of pages, and the instructions that ask for them.

One flat Fact type with a `kind`. It stays a kdb_tools.agent.Quote, so the extraction agent checks
that `quote` is on the page named and sends the model back to fix it when it is not. The extra
fields are optional, and a validator asks for the ones a kind needs, so a model that leaves one out
gets a message that says which and tries again.

    model       a model the paper describes or evaluates          -> a row of `models`
    dataset     a dataset it trains or evaluates on                -> a row of `datasets`
    benchmark   a benchmark it names (written to no table; benchmarks are ontology terms)
    trained_on  a model trained on a dataset, in a role            -> a row of `trained_on`
    result      one number a paper reports, with its conditions    -> a row of `results`

Contested claims are not here yet: a contested row points at entries of other rows' evidence, so
it can only be written after those rows are.
"""

from __future__ import annotations

import re
from typing import Literal

from kdb_tools.agent import Quote
from pydantic import BaseModel, Field, model_validator

NEEDS = {
    "trained_on": ("dataset", "role"),
    "result": ("benchmark", "metric", "value", "trials_reported"),
}


class Fact(Quote):
    entity: str = Field(
        description="the model, dataset or benchmark the sentence is about, named as the paper names it. "
        "For a trained_on or result fact, the model."
    )
    kind: Literal["model", "dataset", "benchmark", "trained_on", "result"]
    sentence: str = Field(description="one sentence in your own words that the quote supports")
    # model and dataset
    aliases: list[str] = Field(default_factory=list, description="other names this paper uses for the model or dataset")
    description: str | None = Field(default=None, description="model or dataset: a short plain statement of what it is")
    model_class: str | None = Field(default=None, description="model: its kind, as a term label such as 'vision-language-action model'")
    collection: list[str] = Field(default_factory=list, description="dataset: how its data was collected, as one or more term labels such as 'teleoperation'. Required")
    # trained_on
    dataset: str | None = Field(default=None, description="trained_on: the dataset the model was trained on")
    role: str | None = Field(default=None, description="trained_on: what the dataset is used for, as a term label such as 'pretraining'")
    # result
    benchmark: str | None = Field(default=None, description="result: the benchmark, as a term label such as 'LIBERO'. Required")
    suite: str | None = Field(default=None, description="result: the suite of the benchmark, as a term label such as 'LIBERO-Spatial'. Required")
    task: str | None = Field(default=None, description="result: the kind of task, as a term label. Required")
    embodiment: str | None = Field(default=None, description="result: the robot, as a term label. Required")
    perturbation: str | None = Field(default=None, description="result: the perturbation applied, as a term label, when there is one")
    metric: str | None = Field(default=None, description="result: what the number measures, such as 'success rate'")
    value: str | None = Field(default=None, description="result: the number exactly as printed, such as 94.5")
    row_label: str | None = Field(default=None, description="result from a table: the row's first cell exactly as printed")
    column_header: str | None = Field(default=None, description="result from a table: the header of the column, such as Long or Average")
    table_context: str | None = Field(default=None, description="result from a table: the line above the table that says which table it is, when there is one")
    trials: int | None = Field(default=None, description="result: the number of trials it was measured over, when the paper says")
    trials_reported: bool | None = Field(default=None, description="result: true when the paper states the number of trials, else false")

    @model_validator(mode="after")
    def _kind_needs(self):
        missing = [f for f in NEEDS.get(self.kind, ()) if getattr(self, f) in (None, "")]
        if missing:
            raise ValueError(f"a {self.kind} fact needs {', '.join(missing)}")
        if self.kind == "result":
            if not re.search(r"\d", self.value):
                raise ValueError(f"value must be the number as printed, not {self.value!r}")
            if self.trials_reported and self.trials is None:
                raise ValueError("trials_reported is true, so give trials; otherwise set trials_reported to false")
            if not self.trials_reported and self.trials is not None:
                raise ValueError("trials is given, so trials_reported must be true")
        return self


class ChunkFacts(BaseModel):
    facts: list[Fact] = Field(default_factory=list)


INSTRUCTIONS = """\
You read pages of a research paper about vision-language-action (VLA) robot models and return facts about the \
models, datasets and benchmarks it describes. Every quote must be one sentence copied word for word from the page \
you name, with that page number.

Pages are given as text. A table appears between [table] and [/table], one row per line with its cells separated by \
' | ', and its header rows first. Text in two columns is given one column after the other.

Return these kinds of fact, and only what the pages say:
- model: a model the paper describes or evaluates. Name it as the paper does. Put the other names the paper uses for \
it in aliases, say what it is in description, and give model_class when a term below fits.
- dataset: a dataset a model is trained or evaluated on, with aliases, description and collection (one or more of the \
collection labels below; every dataset needs one). Use one name for one dataset, and put the other names in aliases.
- trained_on: a model trained on a dataset. entity is the model; give dataset and role.
- result: one number the paper reports for a model. Give one fact per number, never a range or an average you \
computed. entity is the model; give metric and value exactly as printed. Every result needs all four of benchmark, \
suite, task and embodiment, each a label from the lists below (suite is a specific part of the benchmark, such as \
LIBERO-Long, and benchmark is the whole, such as LIBERO). Work them out from the page: LIBERO runs on a Franka Panda \
arm, for example. If the lists have no label for one of the four, do not return that result at all. Give perturbation \
only when the paper applies one. Say whether the paper states the number of trials (trials_reported) and \
give trials when it does.
- benchmark: a benchmark the paper uses or introduces.

A result read from a table: set quote to the row's first cell exactly as printed, set row_label to the same text, \
column_header to the header of the number's column (such as Long, or Average), and table_context to the line above the \
table when it says which table it is (for example which training data it used). The same value can appear in several \
tables, so name its row and column carefully. A result stated in a sentence: quote that sentence and leave the table \
fields empty.

Where a field asks for a term label, use one of the labels listed below. If none fits, leave the field empty and do \
not invent one.
"""