"""Expérience témoin : combien un entraînement SANS AUCUN FAIT NOUVEAU fait-il « oublier » ?

On entraîne le modèle d'origine uniquement sur son propre rejeu (ses ancres), avec la même
dose et la même taille de lot qu'une vraie nuit, plusieurs fois. Ce qu'il perd alors n'est pas
de l'oubli causé par de nouveaux faits : c'est le PLANCHER de perturbation de la mesure.

Le gardien ne doit rejeter une nuit que si elle fait nettement pire que ce plancher.
Les tolérances recommandées sont écrites dans runs/calibration.json, que le gardien lit
automatiquement.

  python experiments/calibrate.py -c configs/rx7700xt.yaml
"""

from __future__ import annotations

import argparse
import copy
import json
import shutil
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hypnos.backend import make_backend  # noqa: E402
from hypnos.config import load_config  # noqa: E402
from hypnos.timing import Chrono  # noqa: E402
from hypnos.cycle import Hypnos  # noqa: E402
from hypnos.guardian import load_suite  # noqa: E402
from hypnos.replay import load_anchor_prompts  # noqa: E402


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main(argv=None):
    _chrono = Chrono()
    p = argparse.ArgumentParser()
    p.add_argument("-c", "--config", default="configs/rx7700xt.yaml")
    p.add_argument("--backend", choices=["hf", "mock"])
    p.add_argument("--runs", type=int, default=3, help="nombre d'entraînements témoins")
    p.add_argument("--examples", type=int, default=160, help="taille du lot (comme une vraie nuit)")
    p.add_argument("--margin", type=float, default=0.01, help="marge ajoutée au plancher (rétention)")
    p.add_argument("--out", default="runs/calibration.json")
    p.add_argument("--work", default="runs/calibration")
    p.add_argument("--cache", default="runs/anchors_cache.json")
    p.add_argument("--keep-kl", action="store_true",
                   help="garder la distillation KL pendant les témoins (par défaut : désactivée)")
    args = p.parse_args(argv)

    cfg = load_config(args.config)
    if args.backend:
        cfg.backend = args.backend
    cfg.guardian.calibration_file = ""          # on mesure, on ne lit pas une ancienne calibration
    if not args.keep_kl:
        # Le témoin doit PERTURBER le modèle sans rien lui apprendre. Avec la KL, réviser ses propres
        # ancres reviendrait à copier le professeur sur lui-même : gradient quasi nul, plancher ≈ 0,
        # tolérances irréalistes. On réapprend donc les ancres par entropie croisée, comme en v0.5.
        cfg.lora.kl_weight = 0.0
    work = Path(args.work)
    if work.exists():
        shutil.rmtree(work)
    cfg.home = str(work / "home")

    suite = load_suite(cfg.guardian.retention_suite)
    backend = make_backend(cfg)
    h = Hypnos(cfg, backend, suite)
    g = h.guardian
    log("Ancres (lues depuis le cache si possible)…")
    h.init_anchors(load_anchor_prompts(cfg), cache=args.cache)
    exam = h.replay.exam_anchors()

    log(f"Examen du modèle d'origine ({len(suite)} questions)…")
    backend.load_adapter(None)
    g.capture_references()
    base = g.measure([], exam)
    log(f"origine : culture générale {base.retention:.2f} · NLL de ses {len(g.references)} réponses justes "
        f"{base.retention_nll:.3f}")

    rows = []
    for i in range(args.runs):
        lora = copy.deepcopy(cfg.lora)
        lora.seed = cfg.lora.seed + i
        batch = h.replay.sample(args.examples)
        log(f"Témoin {i + 1}/{args.runs} : entraînement sur {len(batch)} exemples de rejeu, AUCUN fait nouveau "
            f"(lr {lora.lr:g}, {lora.epochs} époques)…")
        path = backend.train(batch, str(work / f"temoin_{i + 1}"), None, lora)
        backend.load_adapter(path)
        m = g.measure([], exam)
        backend.load_adapter(None)
        n = min(len(base.anchor_nll), len(m.anchor_nll))
        drift = sum(max(0.0, a - b) for b, a in zip(base.anchor_nll, m.anchor_nll)) / max(1, n)
        row = {"run": i + 1, "retention": m.retention, "drop": round(base.retention - m.retention, 4),
               "nll_change": round(m.retention_nll - base.retention_nll, 4), "drift": round(drift, 4)}
        rows.append(row)
        log(f"  → culture {m.retention:.2f} (perte {row['drop']:+.2f}) · NLL bonnes réponses "
            f"{row['nll_change']:+.3f} · dérive {row['drift']:.3f}")

    worst = {k: max(r[k] for r in rows) for k in ("drop", "nll_change", "drift")}
    spread = {k: (statistics.pstdev([r[k] for r in rows]) if len(rows) > 1 else 0.0)
              for k in ("drop", "nll_change", "drift")}
    rec = {
        # Le plancher (pire témoin) + une petite marge : au-delà, c'est de l'oubli réel.
        "max_retention_drop": round(max(0.01, worst["drop"] + args.margin), 3),
        "max_retention_nll": round(max(0.02, worst["nll_change"] + 2 * spread["nll_change"] + 0.02), 3),
        "max_drift": round(max(cfg.guardian.max_drift, worst["drift"] * 1.5), 3),
    }
    if worst["drop"] > 0.2:
        print("\n" + "=" * 80)
        print(f"❌ CALIBRATION REFUSÉE : un témoin SANS aucun fait nouveau a perdu {worst['drop']:.2f} de culture "
              "générale. Ce n'est pas un plancher de bruit, c'est un entraînement cassé (cache d'ancres corrompu ?).")
        print(f"   Rien n'a été écrit ; {args.out} est inchangé. Réponses d'un témoin : "
              f"python experiments/diff_retention.py --run {args.work} --adapters {work / 'temoin_1'}")
        sys.exit(2)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"model": cfg.model.name, "lora": {"lr": cfg.lora.lr, "epochs": cfg.lora.epochs,
                                                                 "r": cfg.lora.r},
                               "examples": args.examples, "base": {"retention": base.retention,
                                                                   "retention_nll": base.retention_nll},
                               "controls": rows, "recommended": rec}, ensure_ascii=False, indent=2),
                   encoding="utf-8")

    print("\n" + "=" * 80)
    print(f"PLANCHER DE PERTURBATION (entraînement sans aucun fait nouveau, {args.runs} témoins)")
    print(f"  perte de culture générale : pire {worst['drop']:+.2f}")
    print(f"  hausse NLL bonnes réponses : pire {worst['nll_change']:+.3f}")
    print(f"  dérive des ancres          : pire {worst['drift']:.3f}")
    print("Tolérances recommandées pour le gardien :")
    for k, v in rec.items():
        print(f"  {k:20} = {v}")
    print(f"→ écrit dans {out} (le gardien le lit automatiquement)")
    print(f"Durée totale : {_chrono}")
    return rec


if __name__ == "__main__":
    main()
