"""Генерация ответов Igpt-Neuro.

Двухступенчатая схема:
1) нейросеть строит эмбеддинг вопроса и находит ближайший вопрос корпуса
   (retrieval) — так знания берутся из памяти, а не выдумываются;
2) если совпадение уверенное, отдаётся натренированный ответ;
   иначе ответ пробует сгенерировать сам трансформер (свободная генерация).
"""

import os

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


def reply(user_text, min_similarity=0.86, seed=None):
    text = (user_text or "").strip()
    if not text:
        return "Напиши что-нибудь, и я отвечу."
    c = ensure_model()
    best_sim, _, best_a = c["matcher"].top(text, k=1)[0]
    if best_sim >= min_similarity:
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