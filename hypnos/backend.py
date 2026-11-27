"""Interface du « cerveau » et un cerveau factice pour les tests.

Le vrai cerveau (transformers + PEFT) est dans hf_backend.py. Le reste
d'HYPNOS ne parle qu'à cette interface : on peut donc brancher llama.cpp,
MLX ou un autre moteur sans toucher au cycle de sommeil.
"""

from __future__ import annotations

import json
import random
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

from .config import HypnosConfig, LoraConfig
from .text import normalize


@dataclass
class Example:
    prompt: str
    target: str
    source: str = "episode"   # episode | dream | replay | anchor
    night: int = 0

    def to_dict(self) -> dict:
        return {"prompt": self.prompt, "target": self.target, "source": self.source, "night": self.night}

    @classmethod
    def from_dict(cls, d: dict) -> "Example":
        return cls(d["prompt"], d["target"], d.get("source", "replay"), d.get("night", 0))


class Backend(ABC):
    current_adapter: str | None = None

    @abstractmethod
    def generate(self, prompt: str, max_new_tokens: int = 256, temperature: float = 0.0) -> str:
        """Réponse du modèle (avec l'adaptateur actuellement chargé)."""

    @abstractmethod
    def nll(self, prompt: str, target: str, eos: bool = True) -> float:
        """Log-vraisemblance négative moyenne par token de `target` sachant `prompt`
        (eos=False : sans exiger que la réponse s'arrête juste après)."""

    def generate_batch(self, prompts: list[str], max_new_tokens: int = 256,
                       temperature: float = 0.0) -> list[str]:
        """Plusieurs réponses d'un coup. Par défaut : une à une (les backends rapides surchargent)."""
        return [self.generate(p, max_new_tokens=max_new_tokens, temperature=temperature) for p in prompts]

    def nll_batch(self, pairs: list[tuple[str, str]], eos: bool = True) -> list[float]:
        """NLL de plusieurs (prompt, cible) d'un coup. Par défaut : une à une."""
        return [self.nll(p, t, eos=eos) for p, t in pairs]

    @abstractmethod
    def train(self, examples: list[Example], out_dir: str, init_adapter: str | None,
              lora: LoraConfig) -> str:
        """Entraîne un adaptateur LoRA (en partant de `init_adapter`), le sauve, renvoie son chemin.
        L'adaptateur chargé avant l'appel doit l'être encore après."""

    @abstractmethod
    def load_adapter(self, path: str | None) -> None:
        """Charge un adaptateur (None = modèle de base)."""


# --------------------------------------------------------------------------
# Cerveau factice : une table de souvenirs à capacité limitée.
# Il reproduit volontairement l'oubli catastrophique : apprendre de nouvelles
# choses sans rejeu chasse les plus anciennes.
# --------------------------------------------------------------------------

class MockBackend(Backend):
    """Jouet volontairement simpliste : il sert à tester la mécanique, pas à prouver quoi que ce soit.

    Oubli simulé : à chaque entraînement, chaque souvenir absent du lot est
    oublié avec une probabilité  forget_rate × max(0, 1 − 2 × part_de_rejeu).
    Sans rejeu on oublie ; avec un rejeu 1:1 on n'oublie (presque) plus.
    """

    def __init__(self, base_knowledge: dict[str, str] | None = None, forget_rate: float = 0.25, seed: int = 0):
        self.base = {normalize(k): v for k, v in (base_knowledge or {}).items()}
        self.forget_rate = forget_rate
        self.memory: dict[str, str] = dict(self.base)
        self.current_adapter = None
        self.rng = random.Random(seed)
        self.train_calls = 0

    # -- génération ------------------------------------------------------
    def generate(self, prompt: str, max_new_tokens: int = 256, temperature: float = 0.0) -> str:
        m = re.search(r"«(.+?)»", prompt, re.S)
        inner = m.group(1).strip() if m else ""
        if prompt.startswith("Voici une question sur un sujet imaginaire"):
            n = int(re.search(r"Écris (\d+)", prompt).group(1))
            return "\n".join(f"Quelle est la capitale du pays réel numéro {i + 1} ?" for i in range(n))
        if prompt.startswith("Reformule"):
            n = int(re.search(r"(\d+)", prompt).group(1))
            return "\n".join(f"{i + 1}. Dis-moi, {inner.rstrip('?')} ? (variante {i + 1})" for i in range(n))
        if prompt.startswith("Voici un fait"):
            return f"Question : peux-tu me rappeler ceci — {inner[:60]} ?"
        if prompt.startswith("Explique"):
            return f"En clair : {inner}"
        if prompt.startswith("Imagine"):
            return f"Situation : un collègue se demande ceci. Question : {inner[:60]} ?"
        return self.memory.get(normalize(prompt), "Je ne sais pas.")

    def nll(self, prompt: str, target: str, eos: bool = True) -> float:
        known = self.generate(prompt)       # le modèle « croit » ce qu'il répondrait
        return 0.1 if normalize(known) == normalize(target) else 2.0

    # -- apprentissage ---------------------------------------------------
    def train(self, examples, out_dir, init_adapter, lora):
        self.train_calls += 1
        mem = self._read(init_adapter)
        replay_share = sum(e.source in ("replay", "anchor") for e in examples) / max(1, len(examples))
        dose = min(1.0, lora.lr / 2e-4)    # plus la dose est forte, plus on oublie
        p_forget = self.forget_rate * dose * max(0.0, 1.0 - 2.0 * replay_share)
        touched = {normalize(e.prompt) for e in examples}
        rng = random.Random(lora.seed + self.train_calls)
        for key in sorted(mem):
            if key not in touched and rng.random() < p_forget:
                del mem[key]                # oubli catastrophique
        for ex in examples:
            mem[normalize(ex.prompt)] = ex.target
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "memory.json").write_text(json.dumps(mem, ensure_ascii=False), encoding="utf-8")
        return str(out)

    def load_adapter(self, path):
        self.memory = self._read(path)
        self.current_adapter = path

    def _read(self, path) -> dict[str, str]:
        if not path:
            return dict(self.base)
        return json.loads((Path(path) / "memory.json").read_text(encoding="utf-8"))


def make_backend(cfg: HypnosConfig) -> Backend:
    if cfg.backend == "mock":
        from .guardian import load_suite
        suite = load_suite(cfg.guardian.retention_suite)
        return MockBackend({s["prompt"]: s["answers"][0] for s in suite}, seed=cfg.lora.seed)
    if cfg.backend == "hf":
        from .hf_backend import HFBackend
        return HFBackend(cfg.model)
    raise ValueError(f"Backend inconnu : {cfg.backend}")
