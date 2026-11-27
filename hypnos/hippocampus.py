"""L'hippocampe : décide quels souvenirs de la journée méritent la consolidation.

score = w_surprise · surprise + w_feedback · retour + w_novelty · nouveauté
- surprise  : le modèle actuel trouve-t-il la bonne réponse improbable ? (NLL)
- retour    : une correction vaut plus qu'un pouce levé
- nouveauté : rien de semblable n'est déjà en mémoire longue
"""

from __future__ import annotations

from dataclasses import dataclass

from .backend import Backend
from .config import HippocampusConfig
from .journal import Episode
from .text import similarity


@dataclass
class ScoredEpisode:
    episode: Episode
    surprise: float
    feedback: float
    novelty: float
    score: float


class Hippocampus:
    def __init__(self, cfg: HippocampusConfig, backend: Backend):
        self.cfg = cfg
        self.backend = backend

    @staticmethod
    def feedback_value(ep: Episode) -> float:
        if ep.correction:
            return 1.0                      # le modèle s'est trompé : précieux
        if ep.score is not None and ep.score > 0:
            return 0.5 * ep.score           # bonne réponse confirmée : utile, moins urgent
        return 0.0

    def surprise(self, ep: Episode) -> float:
        nll = self.backend.nll(ep.prompt, ep.target)
        return nll / (nll + 1.0)            # ramené dans [0, 1)

    def novelty(self, ep: Episode, memory_texts: list[str]) -> float:
        if not memory_texts:
            return 1.0
        probe = f"{ep.prompt} {ep.target}"
        return 1.0 - max(similarity(probe, m) for m in memory_texts)

    def score(self, ep: Episode, memory_texts: list[str]) -> ScoredEpisode:
        s, f, n = self.surprise(ep), self.feedback_value(ep), self.novelty(ep, memory_texts)
        c = self.cfg
        total = (c.w_surprise * s + c.w_feedback * f + c.w_novelty * n) / (c.w_surprise + c.w_feedback + c.w_novelty)
        return ScoredEpisode(ep, s, f, n, total)

    def select(self, episodes: list[Episode], memory_texts: list[str]) -> list[ScoredEpisode]:
        scored = sorted((self.score(e, memory_texts) for e in episodes if e.target),
                        key=lambda x: x.score, reverse=True)
        chosen: list[ScoredEpisode] = []
        for se in scored:
            if se.score < self.cfg.min_score or len(chosen) >= self.cfg.max_episodes:
                break
            text = f"{se.episode.prompt} {se.episode.target}"
            if any(similarity(text, f"{c.episode.prompt} {c.episode.target}") >= self.cfg.dedup_threshold
                   for c in chosen):
                continue                    # doublon de la journée
            chosen.append(se)
        return chosen
