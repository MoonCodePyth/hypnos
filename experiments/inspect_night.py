"""Regarder ce que le modèle répond VRAIMENT, avant et après une nuit.

  python experiments/inspect_night.py -c configs/rx7700xt.yaml \
      --adapter runs/experience/hypnos/nightmares/night_0001 --day 1

Affiche pour chaque fait : la question d'origine, la question reformulée,
la bonne réponse, la réponse du modèle d'origine et celle du modèle après la nuit.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hypnos.backend import make_backend  # noqa: E402
from hypnos.config import load_config  # noqa: E402
from hypnos.guardian import load_suite  # noqa: E402
from hypnos.text import answer_recall, normalize  # noqa: E402


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("-c", "--config", default="configs/rx7700xt.yaml")
    p.add_argument("--adapter", required=True, help="dossier d'un adaptateur (adapters/… ou nightmares/…)")
    p.add_argument("--facts", default="data/monde_fictif.jsonl")
    p.add_argument("--day", type=int, default=1)
    args = p.parse_args(argv)

    cfg = load_config(args.config)
    th = cfg.guardian.learn_threshold
    facts = [json.loads(l) for l in Path(args.facts).read_text(encoding="utf-8").splitlines() if l.strip()]
    facts = [f for f in facts if f["day"] == args.day]
    b = make_backend(cfg)

    def ask_all():
        out = []
        for f in facts:
            row = {}
            for field in ("prompt", "probe"):
                a = b.generate(f[field], max_new_tokens=cfg.guardian.max_new_tokens)
                row[field] = (a, answer_recall(f[field], f["correction"], a) >= th)
            out.append(row)
        return out

    b.load_adapter(None)
    base = ask_all()
    b.load_adapter(args.adapter)
    after = ask_all()

    score = {k: [0, 0] for k in ("prompt", "probe")}
    for f, r0, r1 in zip(facts, base, after):
        print("=" * 90)
        print(f"ATTENDU      : {f['correction']}")
        for field, label in (("prompt", "question"), ("probe", "reformulée")):
            print(f"[{label}] {f[field]}")
            for name, r, i in (("  origine", r0, 0), ("  après  ", r1, 1)):
                a, ok = r[field]
                score[field][i] += ok
                print(f"{name} {'✅' if ok else '❌'} {a[:200]!r}")
    n = len(facts)
    print("=" * 90)
    print(f"Questions d'origine : {score['prompt'][0]}/{n} → {score['prompt'][1]}/{n}")
    print(f"Questions reformulées : {score['probe'][0]}/{n} → {score['probe'][1]}/{n}")

    # Culture générale : quelles questions ont changé de statut ?
    suite = load_suite(cfg.guardian.retention_suite)
    if suite:
        def check(item):
            a = b.generate(item["prompt"], max_new_tokens=cfg.guardian.max_new_tokens)
            return a, any(normalize(x) in normalize(a) for x in item["answers"])
        b.load_adapter(None)
        r0 = [check(s) for s in suite]
        b.load_adapter(args.adapter)
        r1 = [check(s) for s in suite]
        print("\n" + "=" * 90)
        print("CULTURE GÉNÉRALE : questions qui ont changé")
        for s, (a0, ok0), (a1, ok1) in zip(suite, r0, r1):
            if ok0 != ok1:
                print("-" * 90)
                print(f"{s['prompt']}   (attendu : {' / '.join(s['answers'])})")
                print(f"  origine {'✅' if ok0 else '❌'} {a0[:200]!r}")
                print(f"  après   {'✅' if ok1 else '❌'} {a1[:200]!r}")
        print("=" * 90)
        print(f"Culture générale : {sum(o for _, o in r0)}/{len(suite)} → {sum(o for _, o in r1)}/{len(suite)}")


if __name__ == "__main__":
    main()
