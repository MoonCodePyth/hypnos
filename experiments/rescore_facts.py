"""Re-note un run avec le score « par clés » (v1.4.1), sans relancer le GPU.

    python experiments/rescore_facts.py runs/long20_v14/facts_detail.csv --facts data/monde_fictif_120.jsonl

Pourquoi : l'ancien score (answer_recall ≥ 0,8) compte faux des réponses justes
(« le mont Keldra, à 4 212 mètres » : haut ≠ haute). Le nouveau (hypnos.text.fact_hit) vérifie
les clés de la réponse : noms propres et nombres de la correction.

Affiche, nuit par nuit, l'ancien et le nouveau total, puis classe les réponses fausses de la
dernière nuit :
  - CONFUSION : le modèle récite un AUTRE fait appris (interférence entre souvenirs) ;
  - autre : réponse inventée, partielle ou hors sujet.
Écrit facts_detail_keys.csv (colonne hit = nouveau score, hit_old = ancien) : on peut le passer
tel quel à analyze_facts.py.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hypnos.text import answer_keys, common_keys, fact_hit, key_pool, stems  # noqa: E402


def confusion(answer: str, fact: dict, facts: list[dict], common: set[str], probe_field: str):
    """Le fait (autre que `fact`) dont l'answer récite le plus de clés distinctives, s'il y en a."""
    got = stems(answer, 2)
    best, score = None, 0
    for g in facts:
        if g is fact:
            continue
        keys = answer_keys(g.get(probe_field) or g.get("prompt", ""), g["correction"], common)
        if not keys:
            continue
        s = len(keys & got) / len(keys)
        if s >= 0.5 and s > score:
            best, score = g, s
    return best


def main(argv=None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("detail", nargs="?", default="runs/long20_v14/facts_detail.csv")
    p.add_argument("--facts", default="data/monde_fictif_120.jsonl")
    p.add_argument("--probe-field", default="probe")
    a = p.parse_args(argv)

    facts = [json.loads(l) for l in open(a.facts, encoding="utf-8") if l.strip()]
    by_probe = {f[a.probe_field]: f for f in facts}
    common = common_keys(facts, a.probe_field)
    pool = key_pool(facts, a.probe_field, common)

    rows = list(csv.DictReader(open(a.detail, encoding="utf-8")))
    missing = {r["probe"] for r in rows if r["probe"] not in by_probe}
    if missing:
        print(f"⚠ {len(missing)} questions absentes de {a.facts} (mauvais fichier de faits ?)")
    out = []
    for r in rows:
        f = by_probe.get(r["probe"])
        if f is None:
            continue
        new = fact_hit(r["probe"], f["correction"], r["answer"], common=common, pool=pool)
        conf = "" if new else (lambda g: f"j{g['day']} · {g['correction'][:70]}" if g else "")(
            confusion(r["answer"], f, facts, common, a.probe_field))
        out.append({**r, "hit_old": r["hit"], "hit": int(new), "confused_with": conf})

    for strategy in sorted({r["strategy"] for r in out}):
        rs = [r for r in out if r["strategy"] == strategy]
        nights = sorted({int(r["night"]) for r in rs})
        print(f"\n=== {strategy} : ancien score → score par clés ===")
        print("nuit   ancien    clés")
        for n in nights:
            xs = [r for r in rs if int(r["night"]) == n]
            old, new = sum(int(r["hit_old"]) for r in xs), sum(r["hit"] for r in xs)
            print(f"{n:>4}  {old:>3}/{len(xs):<3}  {new:>3}/{len(xs):<3}  ({new - old:+d})")

        last = [r for r in rs if int(r["night"]) == nights[-1]]
        wrong = [r for r in last if not r["hit"]]
        conf = [r for r in wrong if r["confused_with"]]
        print(f"\nDernière nuit : {len(wrong)} réponses fausses, dont {len(conf)} CONFUSIONS "
              f"(le modèle récite un autre fait) et {len(wrong) - len(conf)} autres.")
        for r in conf[:20]:
            print(f"  - {r['probe']}\n      répond avec : {r['confused_with']}")
        others = [r for r in wrong if not r["confused_with"]]
        if others:
            print("\nAutres erreurs :")
            for r in others[:20]:
                print(f"  - {r['probe']}\n      → {r['answer'][:110]}")

        fixed = defaultdict(int)
        for r in rs:
            if r["hit"] and not int(r["hit_old"]):
                fixed[r["probe"]] += 1
        if fixed:
            print(f"\nRéponses justes que l'ancien score comptait fausses : {len(fixed)} questions, par ex. :")
            for q in list(fixed)[:6]:
                ex = next(r for r in rs if r["probe"] == q and r["hit"] and not int(r["hit_old"]))
                print(f"  - {q}\n      → {ex['answer'][:110]}")

    dest = Path(a.detail).with_name("facts_detail_keys.csv")
    with dest.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["strategy", "night", "fact_day", "probe", "hit", "hit_old",
                                           "confused_with", "answer"], extrasaction="ignore")
        w.writeheader(); w.writerows(out)
    print(f"\nÉcrit : {dest}  (→ python experiments/analyze_facts.py {dest})")


if __name__ == "__main__":
    main()
