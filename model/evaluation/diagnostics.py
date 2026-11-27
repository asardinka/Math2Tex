import argparse
from pathlib import Path

from corpus.io import json_line, read_rows, save_json
from settings import CONTEXT, MODELS, RESPONSE_LIMIT, USER_LIMIT, format_answer, format_prompt, load_tokenizer


def matrix_case(index):
    first = [
        "В конспекте по линейной алгебре меня интересует порядок элементов. "
        "Выпиши одну матрицу в круглых скобках: заполняя каждую строку, иди слева направо, "
        "затем перейди к строке ниже. В каждой клетке нужен ровно один целый коэффициент. "
        "Дробей и вычислений здесь нет."
    ]
    positions = ("самом левом", "следующем", "третьем", "четвёртом", "пятом", "шестом",
                 "седьмом", "восьмом", "девятом", "десятом", "одиннадцатом")
    labels = ("верхняя", "вторая", "третья", "четвёртая", "пятая", "нижняя")
    lengths = (6, 10, 11)
    width = lengths[index % len(lengths)]
    entries = [[((row + 1) * 29 - 17 * col + 13 * index) % 83 - 41 for col in range(width)]
               for row in range(6)]
    for label, row in zip(labels, entries, strict=True):
        cells = []
        for position, number in zip(positions[:width], row, strict=True):
            absolute = abs(number)
            if number < 0:
                cells.append(f"на {position} месте стоит отрицательное число минус {absolute}")
            elif number == 0:
                cells.append(f"на {position} месте нужен нуль")
            else:
                cells.append(f"на {position} месте стоит положительное число {absolute}")
        first.append(f"Теперь {label} строка: " + "; ".join(cells) + ". ")
    body = r"\\".join("&".join(map(str, row)) for row in entries)
    return " ".join(first), r"\begin{pmatrix}" + body + r"\end{pmatrix}", "linear_algebra"


def piecewise_case(index):
    lower = -33 + index
    stages = [lower + step * 4 for step in range((14, 17, 18)[index])]
    prefix = (
        "Обозначь функцию буквой g с аргументом x, используй одну запись по частям. "
        "Я диктую ветви в порядке возрастания границ. Границы после каждой ветви "
        "не переносятся в соседнюю ветвь: принадлежность концов определена отдельно в каждой строке. "
        "Вне перечисленных полуинтервалов значение функции равно нулю."
    )
    clauses, targets = [], []
    for i, (lo, hi) in enumerate(zip(stages, stages[1:])):
        coefficient = 2 + (3 * i + index) % 17
        constant = 2 + (5 * i + index) % 13
        clauses.append(
            f"Ветвь номер {i + 1}. Если x больше или равен {lo}, но меньше {hi}, "
            f"значение задаётся как произведение {coefficient} и x в квадрате, из которого вычтено "
            f"число {constant}. Эти границы относятся только к данной ветви."
        )
        targets.append(rf"{coefficient}x^2-{constant},&{lo}\le x<{hi}")
    targets.append(r"0,&\text{иначе}")
    return " ".join([prefix, *clauses]), r"g(x)=\begin{cases}" + r"\\".join(targets) + r"\end{cases}", "elementary_algebra"


def long_diagnostics():
    for generator in (matrix_case, piecewise_case):
        for index in range(3):
            text, latex, topic = generator(index)
            yield {
                "id": f"diagnostic-{generator.__name__}-{index}", "family_id": f"diagnostic.{generator.__name__}",
                "topic": topic, "difficulty": "hard", "text": text,
                "status": "ok", "latex": latex, "alternatives": [],
            }


def percentiles(values):
    values = sorted(values)
    return {
        "min": values[0], "p50": values[(len(values) - 1) // 2],
        "p95": values[(95 * len(values) - 1) // 100], "max": values[-1],
    }


def lengths(tokenizer, rows):
    user, prompt, target = [], [], []
    for row in rows:
        user.append(len(tokenizer.encode(row["text"], add_special_tokens=False)))
        prompt.append(len(tokenizer.encode(format_prompt(tokenizer, row["text"]), add_special_tokens=False)))
        target.append(len(tokenizer.encode(format_answer(row) + tokenizer.eos_token, add_special_tokens=False)))
    return {
        "n": len(user), "user": percentiles(user), "prompt_with_template": percentiles(prompt),
        "answer_with_eos": percentiles(target),
        "over_input_limit": sum(count > USER_LIMIT for count in user),
        "over_context": sum(p + t > CONTEXT for p, t in zip(prompt, target)),
        "over_answer_limit": sum(count > RESPONSE_LIMIT for count in target),
        "rows": [{"id": row["id"], "user": u, "prompt": p, "target": t}
                 for row, u, p, t in zip(rows, user, prompt, target)],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--base-08")
    parser.add_argument("--base-2b")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    long = list(long_diagnostics())
    with (args.out / "long.jsonl").open("w", encoding="utf-8", newline="\n") as stream:
        for row in long:
            stream.write(json_line(row))
    sets = {name: list(read_rows(args.pilot / f"{name}.jsonl"))
            for name in ("train", "validation", "synthetic_test")}
    sets["long_diagnostic"] = long
    report = {}
    for candidate, base in zip(MODELS, (args.base_08, args.base_2b), strict=True):
        tokenizer = load_tokenizer(candidate, base)
        report[candidate] = {name: lengths(tokenizer, data) for name, data in sets.items()}
    save_json(args.out / "token_lengths.json", report)
    representatives = {}
    for row, stats in zip(sets["validation"], report["0.8b"]["validation"]["rows"], strict=True):
        if stats["prompt"] <= 128 and stats["target"] <= 65:
            bucket = representatives.setdefault(row["family_id"], [])
            if len(bucket) < 12:
                bucket.append(row)
    with (args.out / "short_bench.jsonl").open("w", encoding="utf-8", newline="\n") as stream:
        for group in representatives.values():
            for row in group:
                stream.write(json_line(row))
