"""Свой BPE-токенизатор, написанный с нуля.

Никаких готовых словарей и сторонних токенизаторов: правила слияния пар
символов предлагаются самим текстом, то есть обучаются прямо на корпусе.
"""

import json
import os
import re
from collections import Counter

SPECIAL = ["<pad>", "<bos>", "<eos>", "<unk>", "<user>", "<bot>"]

# Спец-маркеры должны распознаваться целиком, иначе "<bot>" разобьётся
# на "<", "bot", ">" и модель не увидит границу вопроса и ответа.
SPLIT_RE = re.compile(
    r"<bos>|<eos>|<pad>|<unk>|<user>|<bot>|[^\s\wа-яё]+|[\wа-яё]+",
    re.IGNORECASE,
)


class BPETokenizer:
    def __init__(self):
        self.merges = []
        self.vocab = {}
        self.token_to_id = {}
        self.id_to_token = {}
        self._cache = {}

    # ---------------------------------------------------------- обучение
    @staticmethod
    def _pretokenize(text):
        return [piece.lower() for piece in SPLIT_RE.findall(text) if piece.strip()]

    def train(self, texts, num_merges=4000, min_freq=2):
        counts = Counter()
        for text in texts:
            for word in self._pretokenize(text):
                counts[tuple(word) + ("</w>",)] += 1

        word_freq = {tuple(w): c for w, c in counts.items() if c >= 1}
        merges = []
        for _ in range(num_merges):
            pair_counts = Counter()
            for word, freq in word_freq.items():
                for i in range(len(word) - 1):
                    pair_counts[(word[i], word[i + 1])] += freq
            if not pair_counts:
                break
            (best_a, best_b), best_count = pair_counts.most_common(1)[0]
            if best_count < min_freq:
                break
            merges.append((best_a, best_b))
            merged = best_a + best_b
            new_word_freq = {}
            for word, freq in word_freq.items():
                out = []
                i = 0
                while i < len(word):
                    if i < len(word) - 1 and word[i] == best_a and word[i + 1] == best_b:
                        out.append(merged)
                        i += 2
                    else:
                        out.append(word[i])
                        i += 1
                new_word_freq[tuple(out)] = new_word_freq.get(tuple(out), 0) + freq
            word_freq = new_word_freq

        self.merges = merges
        self._rebuild_vocab()
        self._cache.clear()

    def _rebuild_vocab(self):
        tokens = set(SPECIAL)
        for text in ("abcdefghijklmnopqrstuvwxyz"
                     "абвгдеёжзийклмнопрстуфхцчшщъыьэюя"
                     "0123456789.,!?;:()-–—«»\"' "):
            tokens.update(text)
        for a, b in self.merges:
            tokens.add(a)
            tokens.add(b)
            tokens.add(a + b)
        self.vocab = sorted(tokens)
        self.token_to_id = {t: i for i, t in enumerate(self.vocab)}
        self.id_to_token = {i: t for t, i in self.token_to_id.items()}

    def _apply_merges(self, word):
        cached = self._cache.get(word)
        if cached is not None:
            return cached
        tokens = list(word) + ["</w>"]
        for a, b in self.merges:
            out = []
            i = 0
            while i < len(tokens):
                if i < len(tokens) - 1 and tokens[i] == a and tokens[i + 1] == b:
                    out.append(a + b)
                    i += 2
                else:
                    out.append(tokens[i])
                    i += 1
            tokens = out
        result = tuple(tokens)
        self._cache[word] = result
        return result

    # ---------------------------------------------------------- кодирование
    def encode(self, text, add_special=False):
        ids = []
        if add_special:
            ids.append(self.token_to_id["<bos>"])
        for piece in SPLIT_RE.findall(text):
            if not piece.strip():
                continue
            if piece.lower() == "<user>":
                ids.append(self.token_to_id["<user>"])
                continue
            if piece.lower() == "<bot>":
                ids.append(self.token_to_id["<bot>"])
                continue
            for token in self._apply_merges(piece.lower()):
                ids.append(self.token_to_id.get(token, self.token_to_id["<unk>"]))
        if add_special:
            ids.append(self.token_to_id["<eos>"])
        return ids

    def decode(self, ids):
        parts = []
        for i in ids:
            token = self.id_to_token.get(int(i), "<unk>")
            if token in SPECIAL:
                continue
            if token.endswith("</w>"):
                parts.append(token[:-4] + " ")
            else:
                parts.append(token)
        text = "".join(parts)
        text = re.sub(r"\s+([,.!?;:)—»])", r"\1", text)
        text = re.sub(r"«\s+", "«", text)
        return re.sub(r"\s{2,}", " ", text).strip()

    @property
    def vocab_size(self):
        return len(self.vocab)

    # ---------------------------------------------------------- сохранение
    def save(self, path):
        data = {"merges": self.merges, "vocab": self.vocab}
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(data, fh, ensure_ascii=False)

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        tok = cls()
        tok.merges = [tuple(pair) for pair in data["merges"]]
        tok.vocab = data["vocab"]
        tok.token_to_id = {t: i for i, t in enumerate(tok.vocab)}
        tok.id_to_token = {i: t for t, i in tok.token_to_id.items()}
        return tok
