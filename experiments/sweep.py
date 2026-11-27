"""Balayage des doses : trouver la fenêtre « apprend sans oublier » en un seul lancement.

Les rêves sont générés UNE fois, puis chaque dose est entraînée depuis le modèle
d'origine sur exactement les mêmes données : seule la dose change.

Une dose s'écrit  lr:epochs:r:ratio   (ratio = rejeu par exemple nouveau)

  python experiments/sweep.py -c configs/rx7700xt.yaml
  python experiments/sweep.py -c configs/rx7700xt.yaml --doses 1e-4:3:16:2 2e-4:2:16:2

Sortie : runs/sweep/sweep.csv et un tableau trié.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hypnos.backend import Example, make_backend  # noqa: E402
from hypnos.config import load_config  # noqa: E402
from hypnos.timing import Chrono  # noqa: E402
from hypnos.cycle import Hypnos  # noqa: E402
from hypnos.guardian import load_suite  # noqa: E402
from hypnos.replay import load_anchor_prompts  # noqa: E402
from hypnos.text import answer_recall  # noqa: E402

DEFAULT_DOSES = [
    "1.5e-4:3:16:2",
    "2e-4:3:16:2",
    "2e-4:3:16:3",
    "2e-4:4:16:3",
]


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main(argv=None):
    _chrono = Chrono()
    p = argparse.ArgumentParser()
    p.add_argument("-c", "--config", default="configs/rx7700xt.yaml")
    p.add_argument("--backend", choices=["hf", "mock"])
    p.add_argument("--facts", default="data/monde_fictif.jsonl")
    p.add_argument("--day", type=int, default=1)
    p.add_argument("--doses", nargs="+", default=DEFAULT_DOSES)
    p.add_argument("--out", default="runs/sweep")
    p.add_argument("--cache", default="runs/anchors_cache.json")
    args = p.parse_args(argv)

    cfg = load_config(args.config)
    if args.backend:
        cfg.backend = args.backend
    root = Path(args.out)
    if root.exists():
        shutil.rmtree(root)
    cfg.home = str(root / "home")

    facts = [json.loads(l) for l in Path(args.facts).read_text(encoding="utf-8").splitlines() if l.strip()]
    facts = [f for f in facts if f["day"] == args.day]
    suite = load_suite(cfg.guardian.retention_suite)
    anchors = load_anchor_prompts(cfg)

    backend = make_backend(cfg)
    h = Hypnos(cfg, backend, suite)
    g = h.guardian
    th = cfg.guardian.learn_threshold

    log(f"Photographie de {len(anchors)} ancres sur le modèle d'origine…")
    h.init_anchors(anchors, cache=args.cache)
    exam = h.replay.exam_anchors()[: cfg.guardian.anchor_samples]

    for f in facts:
        h.remember(f["prompt"], "", correction=f["correction"])
    log("Rêves (générés une seule fois pour toutes les doses)…")
    episodes, groups = h.prepare(h.journal.pending(), night=1)
    originals = [g[0] for g in groups]
    fresh = [x for g in groups for x in g]
    (root / "dreams.jsonl").write_text(
        "\n".join(json.dumps(e.to_dict(), ensure_ascii=False) for e in fresh), encoding="utf-8")
    log(f"{len(originals)} souvenirs, {len(fresh) - len(originals)} rêves → {root / 'dreams.jsonl'}")

    def evaluate():
        def learned(field):
            return sum(answer_recall(f[field], f["correction"],
                                     backend.generate(f[field], max_new_tokens=cfg.guardian.max_new_tokens)) >= th
                       for f in facts) / len(facts)
        return {"learn_q": learned("prompt"), "learn_probe": learned("probe"),
                "retention": g.retention(), "nll": [backend.nll(a.prompt, a.target) for a in exam]}

    log(f"Examen du modèle d'origine ({len(suite)} questions de culture générale)…")
    backend.load_adapter(None)
    base = evaluate()
    log(f"origine : apprentissage {base['learn_probe']:.2f} · culture générale {base['retention']:.2f}")

    rows = []
    for i, dose in enumerate(args.doses, 1):
        lr, epochs, r, ratio = dose.split(":")
        lora = copy.deepcopy(cfg.lora)
        lora.lr, lora.epochs, lora.r, lora.alpha = float(lr), int(epochs), int(r), 2 * int(r)
        replayed = h.replay.sample(int(len(fresh) * float(ratio)))
        log(f"Dose {i}/{len(args.doses)} [{dose}] : entraînement sur {len(fresh)} + {len(replayed)} rejoués…")
        t0 = time.time()
        path = backend.train(fresh + replayed, str(root / f"dose_{i}"), None, lora)
        backend.load_adapter(path)
        res = evaluate()
        backend.load_adapter(None)
        drift = sum(max(0.0, a - b) for b, a in zip(base["nll"], res["nll"])) / max(1, len(exam))
        row = {"dose": dose, "lr": lr, "epochs": epochs, "r": r, "ratio": ratio,
               "learn_q": res["learn_q"], "learn_probe": res["learn_probe"],
               "retention": res["retention"], "retention_drop": base["retention"] - res["retention"],
               "drift": round(drift, 4), "minutes": round((time.time() - t0) / 60, 1),
               "adapter": path}
        row["ok"] = (row["learn_probe"] >= 0.6 and row["retention_drop"] <= cfg.guardian.max_retention_drop
                     and drift <= cfg.guardian.max_drift)
        rows.append(row)
        log(f"  → apprentissage {row['learn_q']:.2f} (reformulé {row['learn_probe']:.2f}) · "
            f"culture {row['retention']:.2f} · dérive {drift:.3f} · {'✅ FENÊTRE' if row['ok'] else '❌'}")

    with (root / "sweep.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)

    print("\n" + "=" * 92)
    print(f"Modèle d'origine : apprentissage {base['learn_probe']:.2f} · culture générale {base['retention']:.2f}")
    print(f"{'dose (lr:ép:r:rejeu)':22} | appris | reformulé | culture | perte | dérive | verdict")
    for r_ in sorted(rows, key=lambda x: (-x["ok"], -x["learn_probe"], x["retention_drop"])):
        print(f"{r_['dose']:22} | {r_['learn_q']:6.2f} | {r_['learn_probe']:9.2f} | {r_['retention']:7.2f} | "
              f"{r_['retention_drop']:5.2f} | {r_['drift']:6.3f} | {'✅' if r_['ok'] else '❌'}")
    print(f"\nDétails : {root / 'sweep.csv'} · rêves : {root / 'dreams.jsonl'}")
    print(f"Durée totale : {_chrono}")
    return rows


if __name__ == "__main__":
    main()
