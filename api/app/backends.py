from typing import Literal, Protocol

from pydantic import BaseModel, Field


class Translation(BaseModel):
    status: Literal["ok", "ambiguous", "insufficient_input", "unsupported"]
    latex: str | None = None
    alternatives: list[str] = Field(default_factory=list)


class TranslationBackend(Protocol):
    version: str

    def translate(self, text: str) -> Translation: ...


class StubBackend:
    version = "stub-v1"
    translations = {
        "два плюс два": "2+2",
        "корень из икс": r"\sqrt{x}",
        "интеграл от нуля до единицы от икс в квадрате": r"\int_0^1 x^2\,dx",
    }

    def translate(self, text: str) -> Translation:
        normalized = " ".join(text.casefold().split())
        latex = self.translations.get(normalized)
        if latex is None:
            return Translation(status="unsupported")
        return Translation(status="ok", latex=latex)
