"""Petits outils texte sans dépendance : termes-clés, similarité, normalisation."""

from __future__ import annotations

import re
import unicodedata

STOPWORDS = {
    # français
    "alors", "aussi", "autre", "avec", "avoir", "cela", "celle", "celui", "cette",
    "comme", "dans", "depuis", "donc", "elle", "elles", "entre", "est-ce", "était",
    "être", "faire", "leur", "leurs", "mais", "même", "moins", "notre", "nous",
    "plus", "pour", "quand", "quel", "quelle", "quelles", "quels", "sans", "selon",
    "sont", "sous", "toute", "toutes", "tous", "très", "vous", "votre", "quoi",
    "était", "sera", "peut", "doit", "ainsi", "chez", "dont", "lors", "après",
    "avant", "encore", "fait", "faits", "question", "réponse",
    # anglais
    "about", "after", "also", "been", "from", "have", "into", "that", "their",
    "there", "these", "this", "what", "when", "which", "with", "would", "your",
}

_WORD = re.compile(r"[\wÀ-ÿ'-]+", re.UNICODE)


def strip_accents(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", s) if unicodedata.category(c) != "Mn")


def normalize(s: str) -> str:
    """Minuscules, sans accents, espaces compactés."""
    s = strip_accents(s.lower())
    s = re.sub(r"[^\w\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def keyterms(s: str, min_len: int = 4) -> set[str]:
    """Termes porteurs de sens : mots longs hors mots vides, et tous les nombres."""
    out = set()
    for w in _WORD.findall(s.lower()):
        w = w.strip("'-")
        if w.isdigit() or (len(w) >= min_len and w not in STOPWORDS):
            out.add(strip_accents(w))
    return out


def shingles(s: str, n: int = 3) -> set[str]:
    words = normalize(s).split()
    if len(words) < n:
        return {" ".join(words)} if words else set()
    return {" ".join(words[i : i + n]) for i in range(len(words) - n + 1)}


def jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def similarity(x: str, y: str) -> float:
    """Similarité lexicale (Jaccard sur trigrammes de mots)."""
    return jaccard(shingles(x), shingles(y))


def answer_recall(prompt: str, target: str, answer: str) -> float:
    """Part de l'INFORMATION NOUVELLE de `target` (termes absents de la question)
    retrouvée dans `answer`. Recopier la question ne rapporte rien ;
    répondre juste « Brennhaven. » rapporte tout."""
    new = keyterms(target) - keyterms(prompt)
    if not new:
        return keyterm_recall(target, answer)
    return len(new & keyterms(answer)) / len(new)


def keyterm_recall(reference: str, candidate: str) -> float:
    """Part des termes-clés de `reference` retrouvés dans `candidate`."""
    ref = keyterms(reference)
    if not ref:
        return 1.0
    return len(ref & keyterms(candidate)) / len(ref)
