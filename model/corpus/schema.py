from dataclasses import dataclass
from random import Random
from typing import Callable, Literal

Difficulty = Literal["easy", "medium", "hard"]
Status = Literal["ok", "ambiguous", "insufficient"]

TOPICS = (
    "elementary_algebra", "linear_algebra", "abstract_algebra", "number_theory",
    "geometry", "topology", "real_analysis", "functional_analysis", "measure_theory",
    "complex_analysis", "differential_equations", "probability_statistics",
    "discrete_math", "logic", "optimization", "category_theory",
)
DIFFICULTIES = ("easy", "medium", "hard")


@dataclass(frozen=True)
class Example:
    text: str
    latex: str | None
    status: Status = "ok"
    alternatives: tuple[str, ...] = ()


@dataclass(frozen=True)
class Family:
    id: str
    topic: str
    difficulty: Difficulty
    build: Callable[[Random], Example]
