# Math2Tex

Выполняйте команды из каталога model. Для обучения используются Python 3.12, PyTorch с CUDA, RTX 5070 Ti и BF16. Для оценки синтаксиса требуется pdfLaTeX с amsmath, amssymb, mathrsfs и кириллической кодировкой T2A. Для конвертации используется llama.cpp b8185, коммит 2afcdb9777b1bac79fa4bfe284b9bf23085b0469. Для запуска на GTX 1050 проверена более быстрая сборка b12602, коммит 418fe97b5f01b11eeb89f30d8a0459433edbf1d2.

## Среда

~~~powershell
uv venv --python 3.12 .venv
$py = '.\.venv\Scripts\python.exe'
uv pip install --python $py --index-url https://download.pytorch.org/whl/cu128 torch==2.11.0
uv pip install --python $py -r requirements.txt
uv pip install --python $py triton-windows==3.7.1.post27 fla-core==0.5.2 einops==0.8.2 sentencepiece==0.2.1
uv pip install --python $py --no-deps liger-kernel==0.7.0
~~~

Команды обучения автоматически берут из Hugging Face закреплённые ревизии обоих кандидатов. Ключ --base позволяет подать локальный снимок нужной ревизии. Скрипт сохраняет версию torch и модуль ядра линейного внимания вместе с параметрами.

## Корпус и закрытый тест

Версия данных corpus-v2 закреплена в DVC. Тренировочные срезы представляют собой первые 50 000, 150 000 и 500 000 строк одного и того же файла. Генератор предопределяет семейства и их разбиение с seed 50. Из seed начиная с 42 был выбран первый, при котором все три статуса представлены в каждом синтетическом разбиении. Схема, аудит исходного пилота и закрытый набор находятся рядом с кодом. [Схема](corpus/SCHEMA.md) [Аудит пилота](evaluation/PILOT_AUDIT.md)

~~~powershell
.\.venv\Scripts\dvc.exe status
.\.venv\Scripts\dvc.exe checkout
& $py -m corpus.verify data/corpus-v2
& $py -m corpus.build --out data/repro-pilot-v2 --train 3072 --eval 768 --seed 50
& $py -m corpus.build --out data/repro-corpus-v2 --train 500000 --eval 768 --seed 50
& $py -m evaluation.diagnostics --pilot data/pilot-v2 --out runs/diagnostics
~~~

DVC настроен в режиме no-SCM, поскольку в Math2Tex отсутствует Git-репозиторий. Объекты лежат в локальном кеше .dvc/cache. Хеши JSONL, семейства разбиений, причины отклонения и статистика каждого объёма находятся в manifest.json.

## Обучение и оценка

~~~powershell
& $py -m scripts.train --config configs/lora-scale.json --data data/pilot-v2/train.jsonl --size 3072 --output runs/repro-pilot-08
& $py -m scripts.train --candidate 2b --config configs/lora-2b.json --data data/pilot-v2/train.jsonl --size 3072 --output runs/repro-pilot-2b
& $py -m scripts.scales --config configs/lora-scale.json
.\.venv\Scripts\mlflow.exe ui --backend-store-uri sqlite:///mlflow.db
~~~

Сравнение обучает каждый срез с исходных весов по одному конфигу. Аккумуляция градиентов использует 16 примеров за шаг и усредняет потерю по токенам ответа. MLflow показывает число обработанных примеров, токены с промптом, отдельно токены ответа, шаги, скорость и память. Для возобновления отдельного прогона передайте --resume runs/ИМЯ/step-НОМЕР. При возобновлении сценарий сравнения автоматически находит последний доступный checkpoint.

~~~powershell
& $py -m evaluation.predict_hf --adapter $adapter --data data/corpus-v2/validation.jsonl --out runs/validation.predictions.jsonl
& $py -m evaluation.score --references data/corpus-v2/validation.jsonl --predictions runs/validation.predictions.jsonl --out runs/validation.metrics.json --run-id $runId
~~~

Строгая метрика сравнивает весь объект ответа. Смысловая метрика требует верный статус и совпадение формулы или множества альтернатив после осторожной нормализации TeX. Эта автоматическая оценка даёт нижнюю границу качества. Эквивалентные записи другой структуры проверяются вручную через --review. Каждое решение содержит id, answer_sha256 от JSON-строки ответа и булево semantic. Отчёт хранит метрики и размер выборки по каждому разделу, среднее с равным весом разделов, долю компилируемых ответов среди ответов с формулами и ошибки. Для финальной оценки передайте evaluation/closed_v1.jsonl как references и используйте --split closed.

После трёх прогонов команда scripts.finalists проверяет единое разбиение и хеш закрытого теста, отбирает два запуска по смысловой метрике validation, использует строгое совпадение при равных результатах и сохраняет план до тестирования. Экспорты финалистов закрепляются в DVC.

Если на последнем шаге улучшится смысловая верность, а оценка времени по pilot steady_examples_per_second укладывается в согласованный бюджет, команда corpus.build принимает --train 1000000. При тех же seed и eval первые 500 000 строк воспроизводятся в том же порядке. Для проверки 2B передайте --candidate 2b в команды train и predict_hf и сохраните тот же срез данных.

## Экспорт и запуск

~~~powershell
git clone --depth 1 -b b8185 https://github.com/ggml-org/llama.cpp.git tools/llama.cpp
& $py -m scripts.export --adapter $adapter --version repro-pilot-08 --out exports/repro-pilot-08 --llama-cpp tools/llama.cpp
& $py -m scripts.finalists --llama-cpp tools/llama.cpp
~~~

Используйте llama-quantize из сборки с поддержкой Qwen3.5. Экспорт объединяет LoRA с базовыми весами и сохраняет GGUF Q4_K_M. Команда запуска, версия и хеш экспортированного файла записываются в manifest.json.

~~~bash
git clone --depth 1 -b b12602 https://github.com/ggml-org/llama.cpp.git tools/llama-runtime
cmake -S tools/llama-runtime -B tools/llama-runtime/build -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=61 -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF
cmake --build tools/llama-runtime/build --target llama-server --parallel 4
bash scripts/benchmark_laptop.sh tools/llama-runtime/build/bin/llama-server \
  exports/pilot-08-fast-v2/math2tex-pilot-08-fast-v2-Q4_K_M.gguf pilot-08-fast-v2 runs/laptop \
  --data runs/diagnostics/short_bench.jsonl --data runs/diagnostics/long.jsonl
~~~

Короткий класс определён по целому промпту в пределах 128 токенов и каноническому ответу в пределах 64. Замер использует прогретую модель, один запрос за раз, без повторного использования кеша промпта. Поля latency_ms и client_ms показывают соответственно полный вызов генерации и полный вызов тестового клиента с токенизацией и проверкой лимита. Длинные запросы и превышения лимита выделяются отдельно.

~~~powershell
& $py -m evaluation.record_benchmark runs/laptop/pilot-08-fast-v2.predictions.latency.json --run-id $runId
~~~

~~~powershell
llama-server -m exports/pilot-08-fast-v2/math2tex-pilot-08-fast-v2-Q4_K_M.gguf -ngl 99 -c 1536 -np 1 --jinja --no-cache-prompt --cache-ram 0 --host 127.0.0.1 --port 8095
& $py -m scripts.infer --text 'Запиши определитель матрицы A.'
~~~

Промпт состоит из инструкции и одного русского запроса, режим рассуждений отключён. Лимит пользовательского текста составляет 1000 токенов. Окно модели составляет 1536 токенов, для ответа резервируется до 384. Ответ содержит status, latex и alternatives. При превышении лимита клиент возвращает input_too_long с фактическим и допустимым числом токенов. Этот клиент можно использовать при интеграции как эталон контракта.
