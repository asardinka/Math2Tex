from corpus.io import answer, json_line

MODELS = {
    "0.8b": ("Qwen/Qwen3.5-0.8B", "2fc06364715b967f1860aea9cf38778875588b17"),
    "2b": ("Qwen/Qwen3.5-2B", "15852e8c16360a2fea060d615a32b45270f8a8fc"),
}
SYSTEM = (
    'Преобразуй русский запрос в LaTeX. Верни только JSON с полями status, latex, alternatives. '
    'При одном разборе: status=ok, latex=формула, alternatives=[]. '
    'При неоднозначности: status=ambiguous, latex=null, alternatives=список формул. '
    'Если данных не хватает: status=insufficient, latex=null, alternatives=[]. '
    'Формулы без долларов.'
)
USER_LIMIT = 1000
CONTEXT = 1536
RESPONSE_LIMIT = 384


def messages(text):
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": text}]


def format_prompt(tokenizer, text):
    return tokenizer.apply_chat_template(messages(text), tokenize=False, add_generation_prompt=True,
                                         enable_thinking=False)


def format_answer(row):
    return json_line(answer(row)).rstrip("\n")


def load_tokenizer(candidate, source=None):
    from transformers import AutoTokenizer

    model, revision = MODELS[candidate]
    return AutoTokenizer.from_pretrained(source or model, revision=None if source else revision)
