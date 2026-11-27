"""Détecter la contamination : des termes du monde appris s'infiltrent-ils dans les réponses réelles ?

Hypothèse testée : apprendre « Quelle est la capitale de la Valdorie ? → Brennhaven » peut
abîmer le GABARIT « Quelle est la capitale de X ? » pour tous les X, au point que
« Quelle est la capitale de l'Australie ? » réponde « Brennhaven ».

Vocabulaire fictif = termes présents dans les faits appris mais absents de tout le vocabulaire
« normal » du modèle d'origine (questions et réponses de l'examen, ancres, références).
Les noms propres fictifs (mots à majuscule hors début de phrase) sont la preuve la plus forte.
"""

from __future__ import annotations

import re

from .text import _WORD, keyterms, normalize, strip_accents


def fictional_vocabulary(fact_texts: list[str], reference_texts: list[str]) -> tuple[set[str], set[str]]:
    """Renvoie (termes fictifs, noms propres fictifs)."""
    ref: set[str] = set()
    for t in reference_texts:
        ref |= keyterms(t)
    terms: set[str] = set()
    for t in fact_texts:
        terms |= keyterms(t)
    terms -= ref
    proper: set[str] = set()
    for t in fact_texts:
        for sentence in re.split(r"[.?!«»\n]+", t):
            for i, w in enumerate(_WORD.findall(sentence)):
                w = _ELISION.sub("", w)                      # « l'Isarne » → « Isarne »
                k = strip_accents(w.lower().strip("'-"))
                if i > 0 and w[:1].isupper() and k in terms | _elided(terms):
                    proper.add(k)
    return terms | proper, proper


_ELISION = re.compile(r"^[ldjmnstcLDJMNSTC]['’]")


def _elided(terms: set[str]) -> set[str]:
    return {_ELISION.sub("", t) for t in terms}


def found_terms(text: str, terms: set[str]) -> list[str]:
    return sorted(keyterms(text) & terms)


def retention_diff(before: dict, after: dict, terms: set[str], proper: set[str]) -> dict:
    """Compare deux examens {question: (réponse, juste)}.

    Garde chaque question dont le statut change, et chaque réponse qui contient un nom propre
    fictif absent de la réponse d'origine (contamination même si la réponse reste « juste »)."""
    changed = []
    for q, (a0, ok0) in before.items():
        if q not in after:
            continue
        a1, ok1 = after[q]
        new_proper = sorted((keyterms(a1) & proper) - keyterms(a0))
        new_terms = sorted((keyterms(a1) & terms) - keyterms(a0))
        if ok0 != ok1 or new_proper:
            changed.append({
                "question": q, "before": a0, "after": a1, "ok_before": ok0, "ok_after": ok1,
                "same_text": normalize(a0) == normalize(a1),
                "fictional_proper_nouns": new_proper, "fictional_terms": new_terms,
            })
    return {
        "lost": sum(c["ok_before"] and not c["ok_after"] for c in changed),
        "gained": sum(c["ok_after"] and not c["ok_before"] for c in changed),
        "contaminated": sum(bool(c["fictional_proper_nouns"]) for c in changed),
        "lost_contaminated": sum(c["ok_before"] and not c["ok_after"] and bool(c["fictional_proper_nouns"])
                                 for c in changed),
        "changed": changed,
    }
