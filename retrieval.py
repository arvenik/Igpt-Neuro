"""Retrieval-слой Igpt-Neuro.

Нейросеть превращает вопрос в вектор-эмбеддинг (усреднённые скрытые
состояния по токенам после <bot>). По косинусной близости ищется самый
похожий вопрос в обучающем корпусе, и к его ответу модель привязана.
Так знания из памяти корпуса подставляются устойчиво, без переобучения
"на зубрёжку" — это стандартный приём (retrieval / RAG).
"""

import os

import torch

from data import pairs
from model import IgptNeuro
from tokenizer import BPETokenizer

BASE = os.path.dirname(os.path.abspath(__file__))


class Matcher:
    """Строит эмбеддинги вопросов корпуса и ищет ближайший к запросу."""

    def __init__(self, model, tok):
        self.model = model
        self.tok = tok
        self.queries = []
        self.answers = []
        self.embeds = []

    def _embed_question(self, text):
        ids = self.tok.encode("<user> " + text + " <bot>")
        ids = ids[:self.model.max_len]
        x = torch.tensor([ids], dtype=torch.long)  # (1, seq)
        # батч = 1, прогоняем через модели напрямую
        x = self.model.drop(self.model.tok_emb(x) + self.model.pos_emb(
            torch.arange(x.size(1)).unsqueeze(0)))
        for block in self.model.blocks:
            x = block(x)
        vec = self.model.ln_f(x).mean(dim=1)  # (1, dim)
        return vec[0].detach().float()

    def build(self):
        for user, answer in pairs():
            emb = self._embed_question(user)
            self.queries.append(user)
            self.answers.append(answer)
            self.embeds.append(emb)
        E = torch.stack(self.embeds)
        self.norm = E / E.norm(dim=1, keepdim=True).clamp_min(1e-8)

    @torch.no_grad()
    def top(self, text, k=3):
        q = self._embed_question(text)
        q = q / q.norm().clamp_min(1e-8)
        sims = (q @ self.norm.t())
        idx = sims.topk(min(k, len(sims))).indices.tolist()
        return [(float(sims[i]), self.queries[i], self.answers[i]) for i in idx]