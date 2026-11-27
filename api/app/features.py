import re
from dataclasses import dataclass
from unicodedata import category


TOPIC_PATTERNS = (
    ("differential_equations", re.compile(r"\b(?:дифференциальн\w*\s+уравнен|оду\b)")),
    ("linear_algebra", re.compile(r"\b(?:матриц|определител|детерминант)")),
    ("complex_analysis", re.compile(r"\b(?:вычет|комплексн)")),
    (
        "calculus",
        re.compile(r"\b(?:интеграл|предел|производн|первообразн|ряд(?:а|ы|ов|у|е|ом)?\b)|[∫∑]"),
    ),
    ("algebra", re.compile(r"\b(?:уравнен|неравен|многочлен|полином)")),
    ("arithmetic", re.compile(r"\b(?:плюс|минус|умнож|сумм|разност|произведен|частн|подел)")),
)


@dataclass(frozen=True)
class TextFeatures:
    char_count: int
    math_symbol_ratio: float
    topic: str


def extract_text_features(text: str) -> TextFeatures:
    text = text.strip()
    normalized = text.casefold()
    topic = next((name for name, pattern in TOPIC_PATTERNS if pattern.search(normalized)), "other")
    symbol_count = sum(category(char) == "Sm" or char in "^_*/%\\-" for char in text)
    return TextFeatures(
        char_count=len(text),
        math_symbol_ratio=symbol_count / len(text) if text else 0.0,
        topic=topic,
    )
