import hashlib
import json
import re
import unicodedata
from pathlib import Path

from .schema import DIFFICULTIES, TOPICS

_SPACING = re.compile(r"\\(?:[,;!: ]|quad\b|qquad\b|enspace\b|thinspace\b)")
_SIZE = re.compile(r"\\(?:left|right|big|Big|bigg|Bigg)[lrm]?(?![a-zA-Z])")
_SCRIPT = re.compile(r"([_^])\{([a-zA-Z0-9]|\\[a-zA-Z]+)\}")
_TEXT = re.compile(r"\\(?:text|mathrm|operatorname)\*?\{[^{}]*\}")
_WS = re.compile(r"(\\[a-zA-Z]+)[ \t\r\n]+(?=[a-zA-Z])|[ \t\r\n]+")


def normalize_text(text):
    text = unicodedata.normalize("NFKC", text)
    # Keep mathematical case and punctuation. They can change the requested notation.
    text = "".join(char.lower() if ("А" <= char <= "Я" or char == "Ё") else char for char in text)
    return " ".join(text.replace("ё", "е").split()).rstrip(".?! ")


def normalize_formula(latex):
    latex = latex.strip()
    for left, right in (("$$", "$$"), ("$", "$"), (r"\(", r"\)"), (r"\[", r"\]")):
        if latex.startswith(left) and latex.endswith(right) and len(latex) > len(left) + len(right):
            latex = latex[len(left):-len(right)]
            break
    latex = re.sub(r"\\(?:dfrac|tfrac)(?![a-zA-Z])", r"\\frac", latex)
    latex = _SIZE.sub(" ", _SPACING.sub(" ", latex))
    fragments, start = [], 0
    for item in _TEXT.finditer(latex):
        fragments.extend((_WS.sub(lambda match: match[1] + " " if match[1] else "", latex[start:item.start()]), item.group()))
        start = item.end()
    fragments.append(_WS.sub(lambda match: match[1] + " " if match[1] else "", latex[start:]))
    latex = "".join(fragments)

    def script(match):
        command = match[2].startswith("\\")
        followed_by_letter = re.match(r"[a-zA-Z]", latex[match.end():match.end() + 1]) is not None
        return match[1] + match[2] + (" " if command and followed_by_letter else "")

    return _SCRIPT.sub(script, latex)


def formulas(row):
    return [row["latex"]] if row["status"] == "ok" else row["alternatives"]


def answer(row):
    return {key: row[key] for key in ("status", "latex", "alternatives")}


def valid_answer(row):
    latex, alternatives = row.get("latex"), row.get("alternatives")
    if not isinstance(alternatives, list):
        return False
    if not all(isinstance(value, str) and value.strip() for value in alternatives):
        return False
    status = row.get("status")
    return (
        status == "ok" and isinstance(latex, str) and bool(latex.strip()) and not alternatives
        or status == "ambiguous" and latex is None and len(set(map(normalize_formula, alternatives))) >= 2
        or status == "insufficient" and latex is None and not alternatives
    )


def valid_row(row):
    return (
        isinstance(row.get("id"), str) and bool(row["id"])
        and isinstance(row.get("family_id"), str) and bool(row["family_id"])
        and row.get("topic") in TOPICS and row.get("difficulty") in DIFFICULTIES
        and isinstance(row.get("text"), str) and bool(row["text"].strip())
        and valid_answer(row)
    )


def read_rows(path):
    with Path(path).open(encoding="utf-8-sig") as data:
        for line in data:
            yield json.loads(line)


def json_line(row):
    return json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"


def save_json(path, value):
    with Path(path).open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()
