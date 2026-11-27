import argparse
import json
import random
import sys
from urllib.request import Request, urlopen


BATCH_SIZE = 200
MATRIX_COUNTS = {"reference": 40, "control": 40, "shifted": 140}
TEMPLATES = {
    "arithmetic": (
        "Сколько будет {a} плюс {b}?",
        "Произведение чисел {a} и {b}.",
        "Запиши разность {a} - {b}.",
    ),
    "algebra": (
        "Квадратное уравнение икс в квадрате плюс {a} икс равно {b}.",
        "Многочлен {a} икс в кубе минус {b}.",
        "Перепиши квадратное уравнение x^2 + {a}x = {b}.",
    ),
    "calculus": (
        "Интеграл от {a} до {b} от икс в квадрате.",
        "Ряд от номера {a} до бесконечности, в котором {b} делится на квадрат номера.",
        "Запиши предел дроби {a}/(x + {b}) при икс, стремящемся к бесконечности.",
    ),
    "linear_algebra": (
        "Матрица из двух строк. В первой {a} и {b}, во второй ноль и единица.",
        "Определитель матрицы с диагональю {a} и {b} и нулями вне диагонали.",
        "Запиши матрицу из двух строк. В первой {a} и {b}, во второй ноль и единица.",
        "Запиши матрицу 2×2 с элементами {a} и {b} на главной диагонали и нулями вне её.",
    ),
    "differential_equations": (
        "Дифференциальное уравнение, где производная игрек равна {a} игрек плюс {b}.",
        "Запиши дифференциальное уравнение, где вторая производная игрек равна {a} игрек минус {b}.",
        "Перепиши дифференциальное уравнение y' = {a}y - {b}.",
    ),
    "complex_analysis": (
        "Вычет в точке зет равно {b} для дроби {a} на разность зет и {b}.",
        "Комплексное число с действительной частью {a} и мнимой частью {b}.",
        "Запиши комплексное сопряжение числа {a} + {b}i.",
    ),
}


def make_batches() -> dict[str, list[tuple[str, str]]]:
    generator = random.Random(42)
    pairs = iter(generator.sample(range(90**2), BATCH_SIZE * len(MATRIX_COUNTS)))
    batches = {}
    for name, matrix_count in MATRIX_COUNTS.items():
        other_count = (BATCH_SIZE - matrix_count) // (len(TEMPLATES) - 1)
        samples = []
        for topic, variants in TEMPLATES.items():
            count = matrix_count if topic == "linear_algebra" else other_count
            for index in range(count):
                a, b = divmod(next(pairs), 90)
                text = variants[index % len(variants)].format(a=a + 10, b=b + 10)
                samples.append((topic, text))
        generator.shuffle(samples)
        batches[name] = samples
    return batches


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate one Math2Tex drift demo batch in JSONL format.")
    parser.add_argument("batch", choices=MATRIX_COUNTS)
    parser.add_argument("--api-url", help="Send the batch to POST /translate at this base URL.")
    args = parser.parse_args()
    rows = make_batches()[args.batch]
    sys.stdout.reconfigure(encoding="utf-8")
    if args.api_url is None:
        for _, text in rows:
            print(json.dumps({"text": text}, ensure_ascii=False))
        return

    endpoint = args.api_url.rstrip("/") + "/translate"
    sent = 0
    try:
        for _, text in rows:
            payload = json.dumps({"text": text}, ensure_ascii=False).encode("utf-8")
            request = Request(endpoint, data=payload, headers={"Content-Type": "application/json"})
            with urlopen(request, timeout=10) as response:
                if response.status != 202:
                    parser.exit(1, f"Expected HTTP 202 after {sent} accepted requests, got {response.status}.\n")
                sent += 1
    except (OSError, ValueError) as error:
        parser.exit(1, f"Stopped after {sent}/{len(rows)} accepted requests. {error}\n")
    print(f"{args.batch}: {sent} requests accepted")


if __name__ == "__main__":
    main()
