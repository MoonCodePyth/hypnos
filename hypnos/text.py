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


# --- v1.4.1 : score « par clés » des réponses aux faits -------------------------------------
# answer_recall (ci-dessus) exige 80 % des mots nouveaux de la correction, mot pour mot. Il rate
# des réponses justes : « le mont Keldra, à 4 212 mètres » (haut ≠ haute), « l'église … de
# Torsvåg, 1150 » (l'église ≠ église), « son siège à Brennhaven » (« se trouve » absent).
# fact_hit vérifie plutôt les CLÉS de la réponse : noms propres et nombres de la correction
# absents de la question. Les deux scores sont gardés : l'ancien reste la référence historique.

_ELISION = re.compile(r"^(?:l|d|j|m|n|s|t|c|qu|jusqu|lorsqu|puisqu)['’]", re.IGNORECASE)


def _stem(w: str) -> str:
    """Racine grossière : sans accents, sans élision, sans terminaisons de genre/nombre."""
    w = strip_accents(_ELISION.sub("", w.lower()).strip("'’-"))
    for suf in ("iennes", "ienne", "iens", "ien", "ie", "es", "e", "s", "x"):
        if len(w) - len(suf) >= 4 and w.endswith(suf):
            return w[: -len(suf)]
    return w


def stems(s: str, min_len: int = 4) -> set[str]:
    out = set()
    for w in _WORD.findall(s):
        w2 = _ELISION.sub("", w).strip("'’-")
        if any(ch.isdigit() for ch in w2) or (len(w2) >= min_len and w2.lower() not in STOPWORDS):
            out.add(_stem(w2))
    return out


def _join_digits(s: str) -> str:
    """« 4 212 » → « 4212 » (séparateur de milliers)."""
    return re.sub(r"(?<=\d)[ \u00a0\u202f](?=\d{3}\b)", "", s)


_ARTICLES = {"le", "la", "les", "un", "une", "des", "du", "de", "au", "aux", "the"}


def answer_keys(question: str, correction: str, common: set[str] | frozenset = frozenset()) -> set[str]:
    """Clés d'une correction : noms propres (majuscule hors 1er mot) et nombres, absents de la question.
    Les nombres écrits « 4 212 » sont recollés en « 4212 »."""
    text = re.sub(r"(?<=\d)[   ](?=\d{3}\b)", "", correction)
    words = _WORD.findall(text)
    q = stems(question)
    keys = set()
    for i, w in enumerate(words):
        w2 = _ELISION.sub("", w).strip("'’-")
        if not w2 or w2.lower() in _ARTICLES:
            continue
        if (any(ch.isdigit() for ch in w2) or (i > 0 and w2[0].isupper() and len(w2) >= 3)):
            k = _stem(w2)
            if k not in q:
                keys.add(k)
    # Un nom présent dans beaucoup de faits (Brennhaven, Kessvik…) n'identifie pas la réponse :
    # on ne le garde que s'il est la seule clé.
    return (keys - common) or keys


def name_groups(correction: str) -> list[set[str]]:
    """Noms en plusieurs mots (« Odile Vasquerre », « Sankt Eirik ») : majuscules consécutives."""
    groups, cur = [], []
    for i, w in enumerate(_WORD.findall(_join_digits(correction))):
        w2 = _ELISION.sub("", w).strip("'’-")
        if i > 0 and w2[:1].isupper() and w2.lower() not in _ARTICLES:
            cur.append(_stem(w2))
        else:
            if len(cur) >= 2:
                groups.append(set(cur))
            cur = []
    if len(cur) >= 2:
        groups.append(set(cur))
    return groups


def common_keys(facts: list[dict], probe_field: str = "probe", min_facts: int = 3) -> set[str]:
    """Clés partagées par au moins `min_facts` faits : contexte, pas réponse."""
    from collections import Counter
    c = Counter(k for f in facts for k in answer_keys(f.get(probe_field) or f.get("prompt", ""), f["correction"]))
    return {k for k, n in c.items() if n >= min_facts}


def fact_hit(question: str, correction: str, answer: str, min_share: float = 0.5,
             common: set[str] | frozenset = frozenset(), pool: set[str] | frozenset = frozenset()) -> bool:
    """Réponse juste si elle contient au moins `min_share` des clés de la correction. Sans clé
    (réponse en mots courants : « un ragoût d'orge »), on retombe sur les mots nouveaux racinisés."""
    ans = re.sub(r"(?<=\d)[   ](?=\d{3}\b)", "", answer)
    keys = answer_keys(question, correction, common)
    got = stems(ans, min_len=2)
    if not keys:
        keys = stems(correction) - stems(question)
        if not keys:
            return True
        return len(keys & got) / len(keys) >= 0.6
    matched = keys & got
    if len(matched) / len(keys) < min_share:
        return False
    nums = {k for k in keys if any(ch.isdigit() for ch in k)}
    if nums and not nums <= got:          # un nombre faux = réponse fausse (3,8 km ≠ 4,8 km)
        return False
    for g in name_groups(correction):     # « Odile Laville » ≠ « Odile Vasquerre » : nom entier ou rien
        g &= keys
        if len(g) >= 2 and (g & got) and not g <= got:
            return False
    # Réponse qui récite un AUTRE fait (« Le fleuve Isarne traverse Brennhaven » à « quelle est la
    # capitale ? ») : autant ou plus de clés étrangères que de clés justes → fausse.
    foreign = (pool & got) - stems(_join_digits(correction), 2) - stems(question, 2) - common
    return len(foreign) < len(matched) or not foreign


def key_pool(facts: list[dict], probe_field: str = "probe", common: set[str] | frozenset = frozenset()) -> set[str]:
    """Toutes les clés distinctives des faits (pour repérer une réponse qui récite un autre fait)."""
    return {k for f in facts for k in answer_keys(f.get(probe_field) or f.get("prompt", ""), f["correction"], common)} - set(common)
