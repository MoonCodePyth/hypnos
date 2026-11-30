"""Diagnostic du plafond : quels faits le modèle retient-il, nuit après nuit ?

    python experiments/analyze_facts.py runs/long20_v14/facts_detail.csv

Lit facts_detail.csv (écrit par run_nights.py) et affiche :
  1. le taux de rappel par COHORTE (faits introduits les jours 1-5, 6-10, …) à chaque nuit —
     si les cohortes tardives sont toujours basses dès leur arrivée, c'est la difficulté des faits
     (biais de mesure) ; si les anciennes cohortes s'effondrent, c'est de l'oubli ;
  2. les faits jamais retenus, avec la dernière réponse du modèle ;
  3. les faits appris puis perdus (oubli caractérisé).
"""

from __future__ import annotations

import csv
import sys
from collections import defaultdict


def main(path: str) -> None:
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    if not rows:
        print("fichier vide"); return
    for strategy in sorted({r["strategy"] for r in rows}):
        rs = [r for r in rows if r["strategy"] == strategy]
        nights = sorted({int(r["night"]) for r in rs})
        cohort = lambda d: (int(d) - 1) // 5          # 0 = jours 1-5, 1 = jours 6-10, …
        cohorts = sorted({cohort(r["fact_day"]) for r in rs})
        print(f"\n=== {strategy} ===")
        print("Rappel par cohorte de faits (colonnes) à chaque nuit (lignes) :")
        print("nuit  " + "  ".join(f"j{c * 5 + 1:>2}-{c * 5 + 5:<2}" for c in cohorts) + "   total")
        for n in nights:
            cell = []
            for c in cohorts:
                xs = [int(r["hit"]) for r in rs if int(r["night"]) == n and cohort(r["fact_day"]) == c]
                cell.append(f"{sum(xs):>2}/{len(xs):<3}" if xs else "   -   ")
            tot = [int(r["hit"]) for r in rs if int(r["night"]) == n]
            print(f"{n:>4}  " + "  ".join(cell) + f"   {sum(tot)}/{len(tot)}")

        history = defaultdict(list)                      # probe -> [(night, hit, answer)]
        for r in rs:
            history[r["probe"]].append((int(r["night"]), int(r["hit"]), r["answer"]))
        never = [(p, h[-1][2]) for p, h in history.items() if not any(x[1] for x in h)]
        lost = [(p, max(x[0] for x in h if x[1]), h[-1][2]) for p, h in history.items()
                if any(x[1] for x in h) and not h[-1][1]]
        print(f"\nJamais retenus : {len(never)}")
        for p, a in never[:15]:
            print(f"  - {p}\n      → {a}")
        print(f"\nAppris puis perdus : {len(lost)}")
        for p, last_ok, a in lost[:15]:
            print(f"  - {p} (encore juste à la nuit {last_ok})\n      → {a}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "runs/long20_v14/facts_detail.csv")
