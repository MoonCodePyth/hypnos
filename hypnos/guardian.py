"""Le gardien : aucun nouveau cerveau n'est adopté sans passer l'examen.

Trois mesures, avant et après la nuit :
- rétention : score sur une suite de questions figées (ce qu'on ne doit pas oublier) ;
- apprentissage : le modèle répond-il bien aux questions d'origine des souvenirs
  consolidés ? (il s'est entraîné sur leurs rêves ET sur elles) ;
- dérive : hausse moyenne de NLL sur des ancres jamais révisées, un indicateur précoce d'oubli
  (dans l'esprit du contrôle par KL de STABLE, 2025) ;
- rétention graduelle : NLL des bonnes réponses de culture générale. Compter les réponses qui
  basculent est bruité (une question « limite » bascule au moindre souffle) ; la probabilité de la
  bonne réponse, elle, ne baisse que si le savoir s'efface vraiment.

Les tolérances peuvent être CALIBRÉES par une expérience témoin (experiments/calibrate.py) :
on entraîne le modèle sans aucun fait nouveau et on mesure le « plancher » de perturbation.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .backend import Backend, Example
from .config import GuardianConfig
from .text import answer_recall, normalize


@dataclass
class Measure:
    retention: float
    learning: float
    anchor_nll: list[float]
    retention_nll: float = 0.0
    retention_answers: dict = field(default_factory=dict)   # {question: (réponse, juste)}


@dataclass
class Verdict:
    accepted: bool
    retention_before: float
    retention_after: float
    learning_before: float
    learning_after: float
    drift: float
    reasons: list[str]
    retention_nll_change: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


def load_suite(path: str | Path) -> list[dict]:
    p = Path(path)
    if not p.exists():
        return []
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


class Guardian:
    def __init__(self, cfg: GuardianConfig, backend: Backend, suite: list[dict] | None = None):
        self.cfg = cfg
        self.backend = backend
        self.suite = suite if suite is not None else load_suite(cfg.retention_suite)
        self.max_drop = cfg.max_retention_drop
        self.max_nll = cfg.max_retention_nll
        self.max_drift = cfg.max_drift
        self.calibrated = False
        cal = Path(cfg.calibration_file) if cfg.calibration_file else None
        if cal and cal.exists():
            rec = json.loads(cal.read_text(encoding="utf-8"))["recommended"]
            self.max_drop, self.max_nll, self.max_drift = rec["max_retention_drop"], rec["max_retention_nll"], rec["max_drift"]
            self.calibrated = True

    def _ask(self, prompt: str) -> str:
        return self.backend.generate(prompt, max_new_tokens=self.cfg.max_new_tokens, temperature=0.0)

    def _ask_all(self, prompts: list[str]) -> list[str]:
        return self.backend.generate_batch(prompts, max_new_tokens=self.cfg.max_new_tokens, temperature=0.0)

    def retention_detail(self) -> dict:
        """{question: (réponse, juste)} sur toute la suite de culture générale."""
        out = {}
        answers = self._ask_all([item["prompt"] for item in self.suite])
        for item, a in zip(self.suite, answers):
            out[item["prompt"]] = (a, any(normalize(x) in normalize(a) for x in item["answers"]))
        return out

    def retention(self) -> float:
        if not self.suite:
            return 1.0
        detail = self.retention_detail()
        return sum(ok for _, ok in detail.values()) / len(detail)

    def capture_references(self, path: str | Path | None = None) -> int:
        """À faire avec le MODÈLE D'ORIGINE : ses propres réponses justes deviennent les références
        du thermomètre graduel (une phrase naturelle, pas « Paris » suivi d'un arrêt brutal)."""
        p = Path(path) if path else None
        if p and p.exists():
            self.references = json.loads(p.read_text(encoding="utf-8"))
            return len(self.references)
        self.references = {}
        outs = self._ask_all([item["prompt"] for item in self.suite])
        for item, out in zip(self.suite, outs):
            if any(normalize(a) in normalize(out) for a in item["answers"]):
                self.references[item["prompt"]] = out
        if p:
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(self.references, ensure_ascii=False, indent=0), encoding="utf-8")
        return len(self.references)

    def retention_nll(self) -> float:
        """NLL moyenne des réponses justes du modèle d'origine : baisse graduelle du savoir,
        insensible aux bascules. 0 si aucune référence n'a été capturée."""
        refs = getattr(self, "references", None)
        if not refs:
            return 0.0
        return sum(self.backend.nll_batch(list(refs.items()), eos=False)) / len(refs)

    def learning(self, probes: list[Example]) -> float:
        return self.learning_detail(probes)[0]

    def learning_detail(self, probes: list[Example]) -> tuple[float, list[str]]:
        """Score d'apprentissage ET réponses (v1.5 : les réponses servent à repérer les confusions)."""
        if not probes:
            return 0.0, []
        outs = self._ask_all([p.prompt for p in probes])
        hits = sum(answer_recall(p.prompt, p.target, o) >= self.cfg.learn_threshold
                   for p, o in zip(probes, outs))
        return hits / len(probes), outs

    def measure(self, probes: list[Example], anchors: list[Example]) -> Measure:
        anchors = anchors[: self.cfg.anchor_samples]
        detail = self.retention_detail() if self.suite else {}
        return Measure(
            retention=(sum(ok for _, ok in detail.values()) / len(detail)) if detail else 1.0,
            learning=self.learning(probes),
            anchor_nll=self.backend.nll_batch([(a.prompt, a.target) for a in anchors]),
            retention_nll=self.retention_nll(),
            retention_answers=detail,
        )

    def judge(self, before: Measure, after: Measure, origin_retention: float | None = None) -> Verdict:
        n = min(len(before.anchor_nll), len(after.anchor_nll))
        # Seule une HAUSSE de NLL sur des ancres jamais révisées signale de l'oubli.
        drift = (sum(max(0.0, a - b) for b, a in zip(before.anchor_nll, after.anchor_nll)) / n) if n else 0.0
        nll_up = after.retention_nll - before.retention_nll
        reasons = []
        if not self.cfg.enabled:
            reasons.append("gardien désactivé : adoption sans contrôle")
            accepted = True
        else:
            if before.retention - after.retention > self.max_drop + 1e-9:
                reasons.append(f"oubli : rétention {before.retention:.2f} → {after.retention:.2f}")
            if self.max_nll is not None and nll_up > self.max_nll:
                reasons.append(f"oubli graduel : NLL des bonnes réponses +{nll_up:.3f}")
            if origin_retention is not None and origin_retention - after.retention > self.cfg.max_total_drop + 1e-9:
                reasons.append(f"budget épuisé : rétention {origin_retention:.2f} (origine) → {after.retention:.2f}")
            if drift > self.max_drift:
                reasons.append(f"dérive trop forte sur les ancres : {drift:.3f}")
            if after.learning - before.learning < self.cfg.min_learning_gain:
                reasons.append(f"rien appris : {before.learning:.2f} → {after.learning:.2f}")
            accepted = not reasons
            if accepted:
                reasons.append("rêve accepté")
        return Verdict(accepted, before.retention, after.retention, before.learning,
                       after.learning, drift, reasons, round(nll_up, 4))
