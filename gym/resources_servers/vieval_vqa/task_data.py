"""Task-data schema for the vieval_vqa server: the ``vieval`` block every row carries.

``python -m vieval.gymio export`` writes it (see vieval/gymio.py). It holds the item and its benchmark
card's scoring fields, so the verifier scores without reading a benchmark folder. ``gym env schema``
prints it. Standard library and Pydantic only, as Gym's task-data protocol asks; the rules that need
vieval (no ``fold`` level, no ``contains`` primary) are checked in app.py.
"""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

Level = Literal["raw", "nfc", "basic", "tone", "iy", "number"]
Task = Literal["short", "choice", "yes_no", "open", "temporal"]


class VievalScoring(BaseModel):
    """The benchmark card's scoring fields (vieval/data.py documents the card)."""

    model_config = ConfigDict(extra="forbid")

    metrics: list[str] = Field(
        default_factory=lambda: ["exact", "f1"],
        min_length=1,
        description="The card's metrics; each string metric is scored at every normalisation rung.",
    )
    primary: str | None = Field(default=None, description="The headline metric (default: the first metric).")
    primary_by_task: dict[str, str] | None = Field(default=None, description="A headline metric per task.")
    official_metric: str | None = Field(
        default=None, description="The benchmark's own scorer, reproduced as written (mtvqa_acc, ...)."
    )
    official_level: Level = Field(default="basic", description="The normalisation the official score uses.")
    fair_level: Level = Field(default="number", description="The normalisation the fair score uses.")
    references: Literal["complete", "partial", "withheld"] = "complete"


class VievalTask(BaseModel):
    """One item, as the export wrote it."""

    model_config = ConfigDict(extra="allow")

    benchmark: str = Field(min_length=1, description="The benchmark's name (its card's name).")
    id: str = Field(min_length=1, description="The item's id in that benchmark.")
    task: Task = "short"
    lang: str = Field(default="vi", description="The language the item is asked in.")
    question: str = Field(default="", description="The question; context for the language check.")
    references: list[str] = Field(
        default_factory=list, description="Every accepted answer; for choice items, the letter."
    )
    choices: dict[str, str] | None = Field(default=None, description="Option letter -> text, for choice items.")
    scoring: VievalScoring
    structured: bool = Field(
        default=False, description="The request constrained closed answers (vieval's --so-style structured)."
    )
    run: dict[str, Any] | None = Field(
        default=None, description="Provenance for the importer: split, limit, seed, lang, benchmark folder."
    )


class TaskData(BaseModel):
    model_config = ConfigDict(extra="allow")

    vieval: VievalTask = Field(
        description="The item and its scoring fields.",
        json_schema_extra={"consumed_by": ["verify", "provenance"]},
    )
