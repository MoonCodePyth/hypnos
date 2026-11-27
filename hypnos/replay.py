"""Mémoire longue et rejeu : réviser l'ancien pour ne pas l'oublier.

Deux sources :
- les souvenirs déjà consolidés lors des nuits précédentes ;
- des « ancres » : les réponses du modèle d'origine à des questions générales.
  Rejouer ses propres réponses retient le style et les savoirs de base
  (idée proche de SA-SFT, « Talking to Yourself », 2026).
"""

from __future__ import annotations

import json
import random
from pathlib import Path

from .backend import Backend, Example


class ReplayBuffer:
    def __init__(self, path: str | Path, capacity: int = 2000, seed: int = 0, anchor_share: float = 0.75):
        self.path = Path(path)
        self.capacity = capacity
        self.anchor_share = anchor_share
        self.rng = random.Random(seed)
        self.items: list[Example] = []
        self.seen = 0
        if self.path.exists():
            data = json.loads(self.path.read_text(encoding="utf-8"))
            self.items = [Example.from_dict(d) for d in data["items"]]
            self.seen = data.get("seen", len(self.items))

    def add(self, examples: list[Example]) -> None:
        """Échantillonnage par réservoir : chaque souvenir a la même chance d'être gardé.
        Les ancres ne sont jamais évincées."""
        for ex in examples:
            self.seen += 1
            if len(self.items) < self.capacity:
                self.items.append(ex)
                continue
            j = self.rng.randrange(self.seen)
            if j < self.capacity and self.items[j].source != "anchor":
                self.items[j] = ex

    def exam_anchors(self) -> list[Example]:
        """La moitié des ancres est réservée à l'examen du gardien : jamais révisée.

        Les ancres arrivent ENTRELACÉES (longue, factuelle, longue, factuelle…). Un simple
        « une sur deux » prendrait TOUTES les factuelles pour l'examen et TOUTES les longues pour
        la révision (bug corrigé en v1.0.1). On prend donc les paires impaires : L1 F1, L3 F3…
        → la moitié de CHAQUE type va à l'examen, l'autre moitié à la révision."""
        a = self.anchors()
        return [e for i, e in enumerate(a) if (i // 2) % 2 == 1]

    def _draw(self, items: list[Example], k: int) -> list[Example]:
        """k éléments ; s'il en manque, on révise plusieurs fois les mêmes."""
        if k <= 0 or not items:
            return []
        picked = items * (k // len(items)) + self.rng.sample(items, k % len(items))
        return [Example(e.prompt, e.target, "replay", e.night) for e in picked]

    def train_anchors(self) -> list[Example]:
        exam = {e.prompt for e in self.exam_anchors()}
        return [e for e in self.anchors() if e.prompt not in exam]

    def sample_anchors(self, k: int, template_pool: list[Example] | None = None,
                       template_share: float = 0.0) -> list[Example]:
        """k ancres. Si des ancres de gabarit sont fournies, elles prennent une part fixe (prioritaire).
        Source "anchor" : l'entraînement sait qu'il doit les DISTILLER (KL) et non les réciter."""
        kt = round(k * template_share) if template_pool else 0
        picked = self._draw(template_pool or [], kt) + self._draw(self.train_anchors(), k - kt)
        return [Example(e.prompt, e.target, "anchor", e.night) for e in picked]

    def sample(self, k: int, template_pool: list[Example] | None = None,
               template_share: float = 0.0) -> list[Example]:
        """Rejeu mixte. Une part FIXE va aux ancres de culture générale (anchor_share) :
        les souvenirs consolidés ne peuvent pas la grignoter."""
        others = [e for e in self.items if e.source != "anchor"]
        k_anchor = k if not others else round(k * self.anchor_share)
        return self.sample_anchors(k_anchor, template_pool, template_share) + self._draw(others, k - k_anchor)

    def consolidated(self, dreams_per_memory: int = 2) -> tuple[list[Example], list[Example]]:
        """Tous les souvenirs déjà consolidés, pour reconstruire depuis l'origine.
        Renvoie (souvenirs d'origine, exemples à réentraîner = souvenir + quelques rêves)."""
        originals = [e for e in self.items if e.source == "episode"]
        out = []
        for o in originals:
            dreams = [e for e in self.items if e.source == "dream" and e.target == o.target]
            out += [o] + (dreams if dreams_per_memory < 0 else dreams[:dreams_per_memory])
        return originals, [Example(e.prompt, e.target, "replay", e.night) for e in out]

    def anchors(self) -> list[Example]:
        return [e for e in self.items if e.source == "anchor"]

    def texts(self) -> list[str]:
        return [f"{e.prompt} {e.target}" for e in self.items if e.source != "anchor"]

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        data = {"seen": self.seen, "items": [e.to_dict() for e in self.items]}
        self.path.write_text(json.dumps(data, ensure_ascii=False, indent=0), encoding="utf-8")


def load_anchor_prompts(cfg) -> list[str]:
    """Ancres longues et factuelles ENTRELACÉES : le rejeu comme l'examen couvrent
    les deux formats. Un rejeu qui n'a pas le format de ce qu'on apprend ne protège rien."""
    def read(path):
        p = Path(path) if path else None
        if not p or not p.exists():
            return []
        return [l.strip() for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
    long_, fact = read(cfg.replay.anchors_file), read(cfg.replay.factual_anchors_file)
    out = []
    for i in range(max(len(long_), len(fact))):
        out += [x[i] for x in (long_, fact) if i < len(x)]
    return out


def build_anchors(backend: Backend, prompts: list[str], max_new_tokens: int = 200) -> list[Example]:
    """Photographie le modèle d'origine : ses réponses deviennent des ancres de rejeu."""
    prompts = [p for p in prompts if p.strip()]
    answers = backend.generate_batch(prompts, max_new_tokens=max_new_tokens)
    return [Example(p, a, "anchor", 0) for p, a in zip(prompts, answers)]
