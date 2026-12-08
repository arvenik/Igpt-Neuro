"""Генерация ответов Igpt-Neuro.

Двухступенчатая схема:
1) нейросеть строит эмбеддинг вопроса и находит ближайший вопрос корпуса
   (retrieval) — так знания берутся из памяти, а не выдумываются;
2) если совпадение уверенное, отдаётся натренированный ответ;
   иначе ответ пробует сгенерировать сам трансформер (свободная генерация).
"""

import os
import re

import torch

from model import IgptNeuro
from retrieval import Matcher
from tokenizer import BPETokenizer

BASE = os.path.dirname(os.path.abspath(__file__))
STORE = os.path.join(os.environ.get("LOCALAPPDATA", BASE), "Igpt-Neuro")


def _find(name):
    """Ищет файл модели рядом со скриптом, затем в LOCALAPPDATA."""
    for folder in (BASE, STORE):
        path = os.path.join(folder, name)
        if os.path.exists(path):
            return path
    raise FileNotFoundError(
        "Не найдены файлы модели (%s). Сначала запусти train.py." % name
    )


CACHE = {}


def ensure_model():
    if CACHE.get("model") is not None:
        return CACHE
    tok = BPETokenizer.load(_find("tokenizer.json"))
    ckpt = torch.load(_find("model.pt"), map_location="cpu")
    cfg = ckpt["config"]
    model = IgptNeuro(
        vocab_size=cfg["vocab_size"],
        dim=cfg["dim"], n_layers=cfg["n_layers"], n_heads=cfg["n_heads"],
        max_len=cfg["max_len"],
    )
    model.load_state_dict(ckpt["model"])
    model.eval()
    matcher = Matcher(model, tok)
    matcher.build()
    CACHE.update(model=model, tok=tok, matcher=matcher,
                 context=cfg["max_len"], eos=tok.token_to_id["<eos>"])
    return CACHE


@torch.no_grad()
def _generate(text, max_new=48, temperature=0.6, top_k=30, seed=None):
    c = ensure_model()
    tok, model = c["tok"], c["model"]
    if seed is not None:
        torch.manual_seed(seed)
    ids = tok.encode("<bos> <user> " + text + " <bot>")
    stop = {c["eos"], tok.token_to_id["<bos>"], tok.token_to_id["<user>"]}
    idx = torch.tensor([ids], dtype=torch.long)
    for _ in range(max_new):
        logits, _ = model(idx[:, -c["context"]:])
        logits = logits[:, -1, :] / max(temperature, 1e-4)
        if top_k:
            vals, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            logits[logits < vals[:, [-1]]] = float("-inf")
        nxt = torch.multinomial(torch.softmax(logits, dim=-1), 1)
        idx = torch.cat([idx, nxt], dim=1)
        if int(nxt.item()) in stop:
            break
    out = tok.decode(idx[0].tolist()[len(ids):])
    for special in ("<bot>", "<user>", "<bos>", "<eos>"):
        out = out.replace(special, "")
    return out.strip()


_NUM_WORDS = {
    "ноль": 0, "один": 1, "одна": 1, "два": 2, "две": 2, "три": 3, "четыре": 4,
    "пять": 5, "шесть": 6, "семь": 7, "восемь": 8, "девять": 9, "десять": 10,
    "одиннадцать": 11, "двенадцать": 12, "тринадцать": 13, "четырнадцать": 14,
    "пятнадцать": 15, "шестнадцать": 16, "семнадцать": 17, "восемнадцать": 18,
    "девятнадцать": 19, "двадцать": 20, "тридцать": 30, "сорок": 40,
    "пятьдесят": 50, "шестьдесят": 60, "семьдесят": 70, "восемьдесят": 80,
    "девяносто": 90, "сто": 100, "двести": 200, "триста": 300,
    "четыреста": 400, "пятьсот": 500, "тысяча": 1000,
}

_WORD_OPS = (
    ("умножить на", "*"), ("умножить", "*"), ("разделить на", "/"),
    ("разделить", "/"), ("поделить на", "/"), ("поделить", "/"),
    ("плюс", "+"), ("минус", "-"),
)


def _calc_expr(expr):
    """Считает арифметику без eval: собственный разбор выражения."""
    src = expr.replace("^", "**").replace(":", "/")
    if not src or re.search(r"[^0-9+\-*/%().]", src):
        return None
    tokens = re.findall(r"\d+\.?\d*|\*\*|[-+*/%()]", src)
    pos = 0

    def peek():
        return tokens[pos] if pos < len(tokens) else None

    def take():
        nonlocal pos
        tok = tokens[pos]
        pos += 1
        return tok

    def expr_level():
        val = term()
        while peek() in ("+", "-"):
            op = take()
            val = val + term() if op == "+" else val - term()
        return val

    def term():
        val = power()
        while peek() in ("*", "/", "%"):
            op = take()
            rhs = power()
            if op == "*":
                val *= rhs
            elif op == "/":
                val /= rhs
            else:
                val %= rhs
        return val

    def power():
        val = unary()
        while peek() == "**":
            take()
            val = val ** unary()
        return val

    def unary():
        if peek() == "-":
            take()
            return -unary()
        if peek() == "+":
            take()
            return unary()
        return atom()

    def atom():
        tok = take()
        if tok == "(":
            val = expr_level()
            if peek() == ")":
                take()
            return val
        return float(tok)

    try:
        result = expr_level()
        if pos != len(tokens):
            return None
    except (ZeroDivisionError, IndexError, ValueError, OverflowError):
        return None
    if result != result or result in (float("inf"), float("-inf")):
        return None
    return result


def _fmt(value):
    if float(value).is_integer():
        return str(int(value))
    return ("%.6f" % value).rstrip("0").rstrip(".")


def try_math(text):
    """Возвращает строку-ответ, если в сообщении есть арифметический пример."""
    src = " " + (text or "").lower().replace("ё", "е") + " "
    for phrase, symbol in _WORD_OPS:
        src = src.replace(" " + phrase + " ", " " + symbol + " ")
    for word, value in _NUM_WORDS.items():
        src = re.sub(r"\b" + word + r"\b", str(value), src)
    src = re.sub(r"[^0-9+\-*/%^().]+", "", src)
    if not re.search(r"\d", src) or not re.search(r"[+\-*/%^]", src):
        return None
    value = _calc_expr(src)
    if value is None:
        if re.search(r"/\s*0(?![.\d])", src):
            return "На ноль делить нельзя."
        return None
    return "%s = %s" % (src.replace("**", "^"), _fmt(value))


_STOP_WORDS = {
    "что", "как", "такое", "кто", "это", "какой", "какая", "какие", "сколько",
    "где", "когда", "ты", "вы", "мне", "мой", "моя", "твой", "твоя", "тебя",
    "у", "в", "во", "на", "и", "а", "не", "ли", "же", "бы", "для", "про",
    "чем", "чём", "чего", "есть", "может", "можно", "нужно", "самый", "самая",
}


def _content_words(text):
    words = re.findall(r"[а-яёa-z0-9]+", (text or "").lower().replace("ё", "е"))
    return {w for w in words if w not in _STOP_WORDS and len(w) > 1}


def reply(user_text, min_similarity=0.88, seed=None):
    text = (user_text or "").strip()
    if not text:
        return "Напиши что-нибудь, и я отвечу."
    math_answer = try_math(text)
    if math_answer:
        return math_answer
    c = ensure_model()
    best_sim, best_q, best_a = c["matcher"].top(text, k=1)[0]
    # эмбеддинги иногда сближают несвязанные вопросы, поэтому требуем ещё
    # и общее значимое слово: иначе отвечаем честно, что не знаем.
    overlap = _content_words(text) & _content_words(best_q)
    if best_sim >= min_similarity and (overlap or best_sim >= 0.995):
        return best_a
    return ("Я пока не знаю ответа на это. Добавь вопрос и ответ в data.py, "
            "запусти train.py — и я запомню.")


def main():
    print("Igpt-Neuro готова. /выход — завершить.")
    while True:
        try:
            user = input("Ты: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if user.lower() in ("/выход", "/exit", "выход"):
            break
        print("Igpt-Neuro:", reply(user))


if __name__ == "__main__":
    main()