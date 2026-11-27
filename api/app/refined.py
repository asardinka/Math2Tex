import json
from urllib.request import Request, urlopen

from .backends import Translation


class InferenceUnavailable(RuntimeError):
    pass


# The prompt and compact schema are preserved from the refined-v2 export's paired run.
SYSTEM_PROMPT = (
    "Translate Russian/mixed mathematical descriptions to LaTeX, preserving notation, "
    "scope, indices, dimensions, delimiters and false statements. Do not solve or invent data. "
    'Return only a JSON array: [0,"latex"] for clear input; '
    '[1,"primary","alternative"] (optionally one more alternative) for ambiguity; '
    "[2] for missing information; [3] for non-mathematical/unsupported input. "
    "No explanations, Markdown or math delimiters."
)
MAX_INPUT_TOKENS = 640
MAX_OUTPUT_TOKENS = 384
FORMULA = {"type": "string", "minLength": 1}
OUTPUT_SCHEMA = {"oneOf": [
    {
        "type": "array",
        "items": [{"const": tag}] + [FORMULA] * count,
        "minItems": count + 1,
        "maxItems": count + 1,
    }
    for tag, count in ((0, 1), (1, 2), (1, 3), (2, 0), (3, 0))
]}


class RefinedBackend:
    version = "math2tex-qwen2.5-0.5b-refined-v2-s42-q4_k_m"

    def __init__(self, url: str) -> None:
        self.url = url.rstrip("/")

    def _request(self, path: str, payload: dict | None = None, *, timeout: float) -> dict:
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        request = Request(self.url + path, data=data, headers={"Content-Type": "application/json"})
        try:
            with urlopen(request, timeout=timeout) as response:
                result = json.load(response)
        except (OSError, ValueError) as error:
            raise InferenceUnavailable("llama.cpp request failed") from error
        if not isinstance(result, dict):
            raise InferenceUnavailable("Unexpected llama.cpp response")
        return result

    def check_health(self) -> None:
        if self._request("/health", timeout=1).get("status") != "ok":
            raise InferenceUnavailable("llama.cpp is loading")

    def translate(self, text: str) -> Translation:
        prompt = (
            f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
            f"<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n"
        )
        tokenized = self._request(
            "/tokenize", {"content": prompt, "add_special": False, "parse_special": True}, timeout=10
        )
        tokens = tokenized.get("tokens")
        if not isinstance(tokens, list):
            raise InferenceUnavailable("Invalid tokenizer response")
        if len(tokens) > MAX_INPUT_TOKENS:
            return Translation(status="unsupported")

        response = self._request("/completion", {
            "prompt": tokens,
            "n_predict": MAX_OUTPUT_TOKENS,
            "temperature": 0,
            "repeat_penalty": 1.0,
            "frequency_penalty": 0.0,
            "presence_penalty": 0.0,
            "cache_prompt": False,
            "stream": False,
            "json_schema": OUTPUT_SCHEMA,
        }, timeout=90)
        if response.get("truncated") or response.get("stop_type") != "eos":
            return Translation(status="unsupported")
        return decode_translation(response.get("content", ""))


def decode_translation(raw: str) -> Translation:
    try:
        value = json.loads(raw)
    except (TypeError, ValueError):
        return Translation(status="unsupported")
    if not isinstance(value, list) or not value or type(value[0]) is not int:
        return Translation(status="unsupported")

    tag, *formulas = value
    if tag == 2 and not formulas:
        return Translation(status="insufficient_input")
    if not all(isinstance(formula, str) and formula.strip() for formula in formulas):
        return Translation(status="unsupported")
    if tag == 0 and len(formulas) == 1:
        return Translation(status="ok", latex=formulas[0])
    if tag == 1 and len(formulas) in (2, 3):
        return Translation(status="ambiguous", latex=formulas[0], alternatives=formulas[1:])
    return Translation(status="unsupported")
