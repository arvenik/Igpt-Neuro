"""Обучение трансформера Igpt-Neuro. Запуск: python train.py

Лосс считается только на токенах ОТВЕТА (после <bot>), поэтому модель
учится отвечать, а не заучивать вопросы. Отдельная валидационная выборка
и ранняя остановка берегут от переобучения — иначе модель на маленьком
корпусе просто запоминает фразы и на новых входах выдаёт обрывки.

Сохраняет model.pt и tokenizer.json рядом со скриптом.
"""

import os
import random
import time

import torch

from data import pairs
from model import IgptNeuro
from tokenizer import BPETokenizer

BASE = os.path.dirname(os.path.abspath(__file__))
STORE = os.path.join(os.environ.get("LOCALAPPDATA", BASE), "Igpt-Neuro")


def out_path(name):
    """Куда писать результат: рядом с кодом, а если папка только для чтения —
    в LOCALAPPDATA. Там же его ищет chat.py."""
    for folder in (BASE, STORE):
        try:
            os.makedirs(folder, exist_ok=True)
            probe = os.path.join(folder, ".write_probe")
            with open(probe, "w") as fh:
                fh.write("ok")
            os.remove(probe)
            return os.path.join(folder, name)
        except OSError:
            continue
    raise OSError("Нет папки, доступной для записи модели")

CONTEXT = 96
NUM_MERGES = 1600
STEPS = 1500
BATCH = 24
LR = 1e-3
WARMUP = 60
EVAL_EVERY = 50
PATIENCE = 6

DIM = 160
N_LAYERS = 3
N_HEADS = 4
DROPOUT = 0.25


def build_dataset(tok):
    """Примеры (ids, target_ids): лосс только на ответе модели."""
    bot = tok.token_to_id["<bot>"]
    bos = tok.token_to_id["<bos>"]
    eos = tok.token_to_id["<eos>"]
    rows = []
    for user, answer in pairs():
        prompt = tok.encode("<user> " + user + " <bot>")
        reply = tok.encode(answer) + [eos]
        ids = [bos] + prompt + reply
        ids = ids[:CONTEXT]
        if len(ids) < 4:
            continue
        bot_pos = max((i for i, t in enumerate(ids) if t == bot), default=None)
        if bot_pos is None or bot_pos + 1 >= len(ids):
            continue
        x = ids[:-1]
        y = [-100] * len(x)
        for i in range(bot_pos + 1, len(ids)):
            y[i - 1] = ids[i]
        rows.append((x, y))
    return rows


def make_batch(rows, batch_size, pad_id):
    chosen = [rows[random.randrange(len(rows))] for _ in range(batch_size)]
    width = min(CONTEXT - 1, max(len(x) for x, _ in chosen))
    xb = torch.full((batch_size, width), pad_id, dtype=torch.long)
    yb = torch.full((batch_size, width), -100, dtype=torch.long)
    for i, (x, y) in enumerate(chosen):
        n = min(len(x), width)
        xb[i, :n] = torch.tensor(x[:n])
        yb[i, :n] = torch.tensor(y[:n])
    return xb, yb


def evaluate(model, rows):
    model.eval()
    total, count = 0.0, 0
    with torch.no_grad():
        for i in range(0, len(rows), 8):
            chunk = rows[i:i + 8]
            xb, yb = make_batch(chunk, len(chunk), 0)
            _, loss = model(xb, targets=yb)
            total += float(loss)
            count += 1
    model.train()
    return total / max(count, 1)


def main():
    random.seed(42)
    torch.manual_seed(42)
    torch.set_num_threads(max(1, (os.cpu_count() or 4)))

    print("Собираю корпус и учу токенизатор...")
    from data import build_strings
    tokenizer = BPETokenizer()
    tokenizer.train(build_strings(), num_merges=NUM_MERGES)
    print("Словарь:", tokenizer.vocab_size)
    tokenizer.save(os.path.join(BASE, "tokenizer.json"))

    rows = build_dataset(tokenizer)
    random.shuffle(rows)
    split = int(len(rows) * 0.85)
    train_rows, val_rows = rows[:split], rows[split:]
    print("Примеров: обучающих %d, валидационных %d" % (len(train_rows), len(val_rows)))

    model = IgptNeuro(
        vocab_size=tokenizer.vocab_size,
        dim=DIM, n_layers=N_LAYERS, n_heads=N_HEADS,
        max_len=CONTEXT, dropout=DROPOUT,
    )
    print("Параметров:", model.num_params())

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, betas=(0.9, 0.98),
                                  weight_decay=0.05)
    pad_id = tokenizer.token_to_id["<pad>"]
    warm = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: min((s + 1) / WARMUP, 1.0))

    best_val = float("inf")
    best_state = {k: v.clone() for k, v in model.state_dict().items()}
    bad_evals = 0
    t0 = time.time()

    model.train()
    for step in range(1, STEPS + 1):
        xb, yb = make_batch(train_rows, BATCH, pad_id)
        _, loss = model(xb, targets=yb)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        warm.step()

        if step % EVAL_EVERY == 0:
            val = evaluate(model, val_rows)
            if val < best_val - 1e-5:
                best_val = val
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
                bad_evals = 0
            else:
                bad_evals += 1
            print("step %d/%d train=%.4f val=%.4f best=%.4f (%.0fs)"
                  % (step, STEPS, float(loss), val, best_val, time.time() - t0))
            if bad_evals >= PATIENCE:
                print("Ранняя остановка: валидация перестала улучшаться.")
                break

    model.load_state_dict(best_state)
    torch.save({"model": model.state_dict(), "config": model.config},
               os.path.join(BASE, "model.pt"))
    print("Готово: model.pt (лучший val=%.4f)" % best_val)


if __name__ == "__main__":
    main()