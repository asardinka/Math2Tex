# Math2Tex

Math2Tex переводит русскоязычные описания математических выражений в LaTeX.

В основе Qwen2.5-0.5B-Instruct, дообученная на парах «описание — формула».

## Консольный клиент

Можно установить клиент. В PowerShell команда `math2tex` открывает интерактивный режим. [Скачать установщик для Windows](https://asard.ru/math2tex/download/math2tex-client.zip)
 
Пример использования:


```text
> math2tex "единичная матрица 3 на 3"
\begin{pmatrix}1&0&0\\0&1&0\\0&0&1\end{pmatrix}
```

## HTTP API

API принимает JSON с полем `text` и возвращает формулу в `latex`. При неоднозначном вводе `alternatives` может содержать дополнительные варианты.

```bash
curl https://asard.ru/math2tex/v1/translate \
  -H 'Content-Type: application/json' \
  -d '{"text":"Запиши дробь. В числителе a плюс 3, в знаменателе квадрат b."}'
```

```json
{"status":"ok","latex":"\\frac{a+3}{b^{2}}","alternatives":[]}
```

Если перевод ещё в очереди, сервер вернёт HTTP `202` и `request_id`. Получить результат можно через `GET /math2tex/requests/{request_id}`. [Документация API](https://asard.ru/math2tex/api)

## Запуск

Требуется создать `.env` по образцу `.env.example`. Порт API задаётся через `MATH2TEX_PORT`, бэкенд перевода — через `MODEL_BACKEND`. По умолчанию используется `stub`. [Шаблон настроек](.env.example) · [Конфигурация Compose](compose.yaml)

API, Kafka, n8n, Prometheus и Grafana запускаются одной командой из корня проекта.

```bash
docker compose up -d --build
```

При первом запуске требуется создать топик `math2tex.requests`, импортировать оба workflow и опубликовать их в n8n. [Импорт перевода](n8n/import-kafka.sh) · [Импорт проверки дрейфа](n8n/import-drift.sh)

Для `refined-v2` требуются веса GGUF и Linux-сборка llama.cpp по путям из `compose.yaml`. В `.env` указываются `MODEL_BACKEND=refined-v2` и `COMPOSE_PROFILES=model`. Путь к файлу весов можно переопределить через `MODEL_PATH`.
