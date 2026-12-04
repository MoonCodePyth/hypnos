"""Journal épisodique : la mémoire courte, fragile, de la journée."""

from __future__ import annotations

import json
import os
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class Episode:
    prompt: str
    response: str
    correction: str | None = None    # la bonne réponse, si l'utilisateur l'a donnée
    score: float | None = None       # retour de -1 (mauvais) à +1 (parfait)
    tags: list[str] = field(default_factory=list)
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    ts: float = field(default_factory=time.time)
    consolidated: bool = False
    attempts: int = 0
    dropped: bool = False
    superseded: bool = False         # v1.6 : remplacé par une correction plus récente du même sujet

    @property
    def target(self) -> str | None:
        """Ce qu'il faut apprendre. Une réponse jugée mauvaise sans correction n'apprend rien."""
        if self.correction:
            return self.correction
        if self.score is not None and self.score > 0:
            return self.response
        return None

    @classmethod
    def from_dict(cls, d: dict) -> "Episode":
        known = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        return cls(**known)


class Journal:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.touch(exist_ok=True)

    def append(self, ep: Episode) -> Episode:
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(asdict(ep), ensure_ascii=False) + "\n")
        return ep

    def all(self) -> list[Episode]:
        out = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                out.append(Episode.from_dict(json.loads(line)))
        return out

    def pending(self) -> list[Episode]:
        return [e for e in self.all() if not e.consolidated and not e.dropped and e.target]

    def update(self, episodes: list[Episode]) -> None:
        """Réécrit le journal de façon atomique avec les épisodes modifiés."""
        by_id = {e.id: e for e in episodes}
        merged = [by_id.get(e.id, e) for e in self.all()]
        tmp = self.path.with_suffix(".tmp")
        with tmp.open("w", encoding="utf-8") as f:
            for e in merged:
                f.write(json.dumps(asdict(e), ensure_ascii=False) + "\n")
        os.replace(tmp, self.path)
