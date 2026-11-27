"""Le tisserand de rêves : fabrique des variantes d'un souvenir pour mieux le graver.

Apprendre une seule phrase par cœur ne généralise pas. On fait donc rêver le
modèle : il reformule la question, invente d'autres questions dont le
souvenir est la réponse, l'explique, et l'applique à une situation concrète.
Chaque rêve est filtré pour rester fidèle au souvenir d'origine.
"""

from __future__ import annotations

import re

from .backend import Backend, Example
from .config import DreamConfig
from .journal import Episode
from .text import keyterm_recall, normalize, similarity

PARAPHRASE = ("Reformule la question suivante de {n} façons différentes, sans changer son sens. "
              "Une reformulation par ligne, sans commentaire.\nQuestion : «{q}»")
QUESTION = ("Voici un fait : «{a}»\nÉcris une seule question précise dont la réponse est ce fait. "
            "Réponds uniquement par la question.")
EXPLAIN = "Explique en restant strictement exact, en trois phrases au plus : «{a}»"
SCENARIO = ("Imagine une situation concrète où l'on aurait besoin de ce fait : «{a}»\n"
            "Décris-la en une phrase puis termine par la question que la personne poserait.")

_LIST_PREFIX = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s*")


def _clean_lines(text: str) -> list[str]:
    out = []
    for line in text.splitlines():
        line = _LIST_PREFIX.sub("", line).strip().strip("«»\"")
        line = re.sub(r"^(question|reformulation)\s*\d*\s*:\s*", "", line, flags=re.I)
        if len(line) >= 8:
            out.append(line)
    return out


class DreamWeaver:
    def __init__(self, cfg: DreamConfig, backend: Backend):
        self.cfg = cfg
        self.backend = backend

    def _gen(self, prompt: str) -> str:
        return self.backend.generate(prompt, max_new_tokens=self.cfg.max_new_tokens,
                                     temperature=self.cfg.temperature)

    def dream(self, ep: Episode, night: int = 0) -> list[Example]:
        q, a = ep.prompt, ep.target
        dreams: list[Example] = []

        # 1. Même souvenir, autres mots
        if self.cfg.paraphrases:
            for line in _clean_lines(self._gen(PARAPHRASE.format(n=self.cfg.paraphrases, q=q)))[: self.cfg.paraphrases]:
                dreams.append(Example(line, a, "dream", night))
        # 2. Remonter du fait à la question
        for _ in range(self.cfg.questions):
            lines = _clean_lines(self._gen(QUESTION.format(a=a)))
            if lines:
                dreams.append(Example(lines[-1], a, "dream", night))
        # 3. Expliquer (la cible change : on filtre sa fidélité plus bas)
        for _ in range(self.cfg.explanations):
            expl = self._gen(EXPLAIN.format(a=a)).strip()
            if expl:
                dreams.append(Example(f"Explique-moi : {q}", expl, "dream", night))
        # 4. Appliquer à une situation
        for _ in range(self.cfg.scenarios):
            sc = " ".join(_clean_lines(self._gen(SCENARIO.format(a=a))))
            if sc:
                dreams.append(Example(sc, a, "dream", night))
        return self._filter(ep, dreams)

    def _filter(self, ep: Episode, dreams: list[Example]) -> list[Example]:
        """Écarte les cauchemars : rêves infidèles, vides ou en double."""
        kept: list[Example] = []
        seen = {normalize(ep.prompt)}
        for d in dreams:
            key = normalize(d.prompt)
            if not key or key in seen:
                continue
            if keyterm_recall(ep.target, d.target) < self.cfg.min_keyterm_recall:
                continue
            if any(similarity(d.prompt, k.prompt) > 0.9 for k in kept):
                continue
            seen.add(key)
            kept.append(d)
        return kept

    def weave(self, episodes: list[Episode], night: int = 0) -> list[Example]:
        if not self.cfg.enabled:
            return []
        out: list[Example] = []
        for ep in episodes:
            out.extend(self.dream(ep, night))
        return out
