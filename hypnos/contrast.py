"""v1.5 — Rêves contrastifs : apprendre à NE PAS confondre deux souvenirs voisins.

Diagnostic de la v1.4 (120 faits, 20 nuits) : 26 des 32 erreurs finales sont des CONFUSIONS. Le modèle
sait le fait, mais le rattache à la mauvaise question (« la capitale ? » → « la deuxième ville est
Kessvik »). Les faits de même gabarit (« Le plus X de Valdorie est Y ») interfèrent.

Chaque nuit, on forme des PAIRES de souvenirs :
  1. confusions OBSERVÉES : avant d'entraîner, le cerveau actuel répond à la question de chaque
     souvenir consolidé (déjà fait par le gardien) ; s'il récite un autre souvenir, la paire est formée ;
  2. voisins STATIQUES : pour chaque souvenir, celui dont la question lui ressemble le plus.
Seules les questions d'ENTRAÎNEMENT (« prompt ») servent : jamais les questions d'évaluation.

Pour chaque paire (A, B), deux exemples écrits sans génération (donc toujours fidèles) :
  - les deux questions ensemble, chaque réponse à sa place :
        « Quelle est la capitale de la Valdorie ? Et quelle est la deuxième ville de Valdorie ? »
        → « La capitale de la Valdorie est Brennhaven. La deuxième ville de Valdorie est Kessvik. »
  - la mauvaise réponse proposée, puis corrigée :
        « Quelle est la capitale de la Valdorie ? Est-ce : « La deuxième ville de Valdorie est Kessvik. » ? »
        → « Non. La capitale de la Valdorie est Brennhaven. En revanche, la deuxième ville de Valdorie est Kessvik. »
"""

from __future__ import annotations

from .backend import Example
from .text import answer_keys, common_keys, fact_hit, jaccard, key_pool, stems

_LOWER_OK = ("Le ", "La ", "Les ", "L'", "L’", "Un ", "Une ", "En ", "On ", "Il ", "Elle ", "Quel", "Qui ",
             "Que ", "Qu'", "Combien", "Comment", "Où ", "Dans ", "Pourquoi", "Avec ", "Par ", "Après ", "Depuis ",
             "À ", "Est-", "Sur ", "Pour ")


def _lower_first(s: str) -> str:
    """Minuscule en tête seulement devant un article : « Lumetrix… » reste « Lumetrix… »."""
    return s[0].lower() + s[1:] if s.startswith(_LOWER_OK) else s


def recited(answer: str, fact: Example, memories: list[Example], common: set[str]) -> Example | None:
    """Le souvenir (autre que `fact`) que `answer` récite, s'il y en a un (≥ 50 % de ses clés)."""
    got = stems(answer, 2)
    best, score = None, 0.0
    for g in memories:
        if g is fact or g.target == fact.target:
            continue
        keys = answer_keys(g.prompt, g.target, common)
        if not keys:
            continue
        s = len(keys & got) / len(keys)
        if s >= 0.5 and s > score:
            best, score = g, s
    return best


def find_pairs(memories: list[Example], answers: dict[str, str] | None = None,
               neighbours: int = 1) -> tuple[list[tuple[Example, Example]], int]:
    """Paires (A, B) sans doublon. Renvoie (paires, nombre de confusions observées)."""
    facts = [{"prompt": m.prompt, "correction": m.target} for m in memories]
    common = common_keys(facts, "prompt")
    pool = key_pool(facts, "prompt", common)
    pairs: list[tuple[Example, Example]] = []
    seen: set[frozenset] = set()

    def add(a: Example, b: Example) -> bool:
        k = frozenset((a.target, b.target))
        if a.target == b.target or k in seen:
            return False
        seen.add(k)
        pairs.append((a, b))
        return True

    observed = 0
    for m in memories:                                  # 1. confusions observées
        ans = (answers or {}).get(m.prompt)
        if ans is None or fact_hit(m.prompt, m.target, ans, common=common, pool=pool):
            continue
        g = recited(ans, m, memories, common)
        if g is not None and add(m, g):
            observed += 1
    if neighbours > 0:                                  # 2. voisins statiques (questions qui se ressemblent)
        st = [stems(m.prompt) for m in memories]
        for i, m in enumerate(memories):
            ranked = sorted((j for j in range(len(memories)) if j != i),
                            key=lambda j: jaccard(st[i], st[j]), reverse=True)
            for j in ranked[:neighbours]:
                if jaccard(st[i], st[j]) > 0:
                    add(m, memories[j])
    return pairs, observed


def contrast_examples(pairs: list[tuple[Example, Example]], night: int = 0) -> list[Example]:
    out: list[Example] = []
    for a, b in pairs:
        out.append(Example(f"{a.prompt} Et {_lower_first(b.prompt)}", f"{a.target} {b.target}", "contrast", night))
        out.append(Example(f"{a.prompt} Est-ce : « {b.target} » ?",
                           f"Non. {a.target} En revanche, {_lower_first(b.target)}", "contrast", night))
    return out


def count_confusions(memories: list[Example], answers: list[str]) -> list[dict]:
    """v1.7 (idée de Mohssine Serraji) — MESURER la confusion, sans l'entraîner.

    Pour chaque souvenir : la réponse est-elle fausse ET récite-t-elle un AUTRE souvenir ? Seules les
    questions d'entraînement servent (jamais celles de l'évaluation). Renvoie une ligne par confusion."""
    facts = [{"prompt": m.prompt, "correction": m.target} for m in memories]
    common = common_keys(facts, "prompt")
    pool = key_pool(facts, "prompt", common)
    out = []
    for m, a in zip(memories, answers):
        if fact_hit(m.prompt, m.target, a, common=common, pool=pool):
            continue
        g = recited(a, m, memories, common)
        if g is not None:
            out.append({"question": m.prompt, "expected": m.target, "answer": a[:200], "recites": g.target})
    return out
