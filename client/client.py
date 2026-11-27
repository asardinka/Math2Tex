import argparse
import json
import sys
from time import monotonic, sleep
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from uuid import UUID


DEFAULT_URL = "https://asard.ru/math2tex"


def request_json(url, deadline, data=None):
    remaining = deadline - monotonic()
    if remaining <= 0:
        raise TimeoutError
    request = Request(url, data=data, headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=min(remaining, 30)) as response:
        return json.load(response)


def translate(base, text, timeout):
    deadline = monotonic() + timeout
    try:
        data = json.dumps({"text": text}, ensure_ascii=False).encode("utf-8")
        request_id = UUID(request_json(f"{base}/translate", deadline, data)["request_id"])
        while True:
            row = request_json(f"{base}/requests/{request_id}", deadline)
            if row["state"] == "completed":
                result = row["result"]
                latex, status = result["latex"], result["status"]
                alternatives = result["alternatives"]
                break
            sleep(min(0.5, max(0, deadline - monotonic())))
    except HTTPError as error:
        print(f"Ошибка сервера HTTP {error.code}.", file=sys.stderr)
        return 1
    except TimeoutError:
        print("Истекло время ожидания перевода.", file=sys.stderr)
        return 1
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"Не удалось получить перевод ({error}).", file=sys.stderr)
        return 1

    if not latex:
        message = "Уточни описание формулы." if status == "insufficient_input" else "Модель не перевела запрос."
        print(message, file=sys.stderr)
        return 2
    print(latex)
    if status == "ambiguous":
        print("Есть несколько вариантов перевода.", *alternatives, sep="\n", file=sys.stderr)
    return 0


def main():
    parser = argparse.ArgumentParser(description="Перевод математического описания в LaTeX")
    parser.add_argument("text", nargs="*", help="описание формулы")
    parser.add_argument("--url", default=DEFAULT_URL, help="адрес Math2Tex API")
    parser.add_argument("--timeout", type=int, default=60, help="время ожидания в секундах")
    args = parser.parse_args()
    text = " ".join(args.text).strip()
    if args.timeout <= 0 or (args.text and not text):
        parser.error("Нужны непустой текст и положительный тайм-аут.")

    base = args.url.rstrip("/")
    try:
        if args.text:
            return translate(base, text, args.timeout)

        prompt = "Math2Tex> " if sys.stdin.isatty() else ""
        if prompt:
            print("Введите описание формулы. /exit — выход.")
        while True:
            text = input(prompt).strip()
            if text == "/exit":
                return 0
            if text:
                translate(base, text, args.timeout)
    except EOFError:
        return 0
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.stdin.reconfigure(encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    raise SystemExit(main())
