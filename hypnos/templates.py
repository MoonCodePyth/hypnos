"""Ancres de même gabarit : protéger la FORME de la question que l'on apprend.

Si apprendre « Quelle est la capitale de la Valdorie ? → Brennhaven » abîme le gabarit
« Quelle est la capitale de X ? », la meilleure protection est de distiller, pendant la même nuit,
des questions RÉELLES de même forme : « Quelle est la capitale du Pérou ? », « … du Kenya ? »…
avec les réponses du MODÈLE D'ORIGINE. La distillation KL les tient alors fermement, exactement
là où l'interférence frappe.

Les questions sont écrites par le modèle d'origine lui-même, filtrées pour ne contenir aucun terme
du monde fictif, et jamais identiques à une question de l'examen (qui reste inédit).
"""

from __future__ import annotations

import json
from pathlib import Path

from .backend import Backend, Example
from .dreams import _clean_lines
from .text import keyterms, normalize

TEMPLATE_PROMPT = ("Voici une question sur un sujet imaginaire : «{q}»\n"
                   "Écris {n} questions de même forme, sur des sujets RÉELS et bien connus "
                   "(vrais pays, villes, entreprises, personnes…). "
                   "Une question par ligne, sans numéro et sans réponse.")


class TemplateAnchors:
    def __init__(self, path: str | Path, backend: Backend, exam_prompts: list[str],
                 per_fact: int = 6, max_new_tokens: int = 96):
        self.path = Path(path)
        self.backend = backend
        self.exam = {normalize(p) for p in exam_prompts}
        self.per_fact = per_fact
        self.max_new_tokens = max_new_tokens
        self.store: dict[str, list[dict]] = {}
        if self.path.exists():
            self.store = json.loads(self.path.read_text(encoding="utf-8"))

    def questions_for(self, fact_prompt: str, fictional_terms: set[str], raw: str | None = None) -> list[str]:
        if raw is None:
            raw = self.backend.generate(TEMPLATE_PROMPT.format(q=fact_prompt, n=self.per_fact + 2),
                                        max_new_tokens=200, temperature=0.7)
        out, seen = [], set()
        for line in _clean_lines(raw):
            if not line.rstrip().endswith("?"):
                continue
            key = normalize(line)
            if key in seen or key in self.exam or key == normalize(fact_prompt):
                continue
            if keyterms(line) & fictional_terms:          # aucun terme du monde fictif
                continue
            seen.add(key)
            out.append(line.strip())
        return out[: self.per_fact]

    def ensure(self, fact_prompts: list[str], fictional_terms: set[str]) -> int:
        """Crée les ancres de gabarit manquantes. Les questions ET les réponses viennent du
        modèle d'ORIGINE : on recharge l'adaptateur courant ensuite."""
        todo = [p for p in fact_prompts if p not in self.store]
        if not todo:
            return 0
        previous = self.backend.current_adapter
        self.backend.load_adapter(None)
        made = 0
        try:
            raws = self.backend.generate_batch(
                [TEMPLATE_PROMPT.format(q=fp, n=self.per_fact + 2) for fp in todo],
                max_new_tokens=200, temperature=0.7)
            per_fact = [self.questions_for(fp, fictional_terms, raw) for fp, raw in zip(todo, raws)]
            flat = [q for qs in per_fact for q in qs]
            answers = iter(self.backend.generate_batch(flat, max_new_tokens=self.max_new_tokens))
            for fp, qs in zip(todo, per_fact):
                self.store[fp] = [{"prompt": q, "target": next(answers)} for q in qs]
                made += len(qs)
        finally:
            self.backend.load_adapter(previous)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.store, ensure_ascii=False, indent=1), encoding="utf-8")
        return made

    def pool(self, fact_prompts: list[str] | None = None) -> list[Example]:
        """Ancres de gabarit des faits donnés (tous si None), prêtes à être distillées."""
        keys = self.store if fact_prompts is None else [p for p in fact_prompts if p in self.store]
        return [Example(d["prompt"], d["target"], "anchor", 0) for k in keys for d in self.store[k]]
