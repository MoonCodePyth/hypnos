"""Expérience « 30 nuits » : HYPNOS contre ses ablations et contre le RAG.

Chaque jour, le modèle découvre de nouveaux faits d'un monde fictif (donc
impossibles à connaître d'avance), se fait corriger, puis dort. Après chaque
nuit on mesure :
  - apprentissage : réponses justes aux questions REFORMULÉES (champ `probe`)
    sur tous les faits vus jusque-là → généralisation, pas du par cœur ;
  - rétention : suite de culture générale figée → oubli catastrophique.

Stratégies :
  hypnos       tout activé (rêves + rejeu + gardien + dosage automatique)
  hypnos_stack    chaque nuit s'entraîne PAR-DESSUS le LoRA de la veille
  hypnos_rebuild  chaque nuit reconstruit un LoRA NEUF depuis le modèle d'origine
  hypnos_nokl     comme la config, mais sans distillation KL (ablation)
  hypnos_tpl      comme la config, avec les ancres de même gabarit que les faits appris
  hypnos_sqrt     hypnos_tpl + budget qui grandit en racine du nombre de faits
  hypnos_sqrt_x2  hypnos_sqrt + révision des anciens faits ×2 dès le 1er essai
  no_dosage    gardien sans dosage automatique (une seule tentative par nuit)
  no_dreams    sans rêves
  no_replay    sans rejeu
  no_guardian  sans gardien
  naive        fine-tuning brut : ni rêves, ni rejeu, ni gardien
  rag          aucun entraînement : on colle les faits pertinents dans le prompt

Exemple :
  python experiments/run_nights.py -c configs/rx7700xt.yaml --strategies hypnos naive rag
"""

from __future__ import annotations

import argparse
import copy
import time
import csv
import json
import shutil
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hypnos.backend import Backend, make_backend  # noqa: E402
from hypnos.config import HypnosConfig, load_config  # noqa: E402
from hypnos.cycle import Hypnos  # noqa: E402
from hypnos.guardian import load_suite  # noqa: E402
from hypnos.replay import load_anchor_prompts  # noqa: E402
from hypnos.timing import Chrono, fmt_duration  # noqa: E402
from hypnos.text import answer_recall, normalize, similarity  # noqa: E402

STRATEGIES = {
    "hypnos": {},
    "hypnos_stack": {"rebuild": False},
    "hypnos_rebuild": {"rebuild": True},
    "hypnos_nokl": {"kl": False},
    "hypnos_tpl": {"templates": True},
    "hypnos_sqrt": {"templates": True, "budget": "sqrt"},
    "hypnos_sqrt_x2": {"templates": True, "budget": "sqrt", "past_start": 2},
    "no_dosage": {"dosage": False},
    "no_dreams": {"dreams": False},
    "no_replay": {"replay": False},
    "no_guardian": {"guardian": False},
    "naive": {"dreams": False, "replay": False, "guardian": False},
}


def strategy_config(base: HypnosConfig, name: str, root: Path, equal_examples: int = 0) -> HypnosConfig:
    cfg = copy.deepcopy(base)
    cfg.home = str(root / name)
    flags = STRATEGIES[name]
    cfg.dreams.enabled = flags.get("dreams", True)
    cfg.replay.enabled = flags.get("replay", True)
    cfg.guardian.enabled = flags.get("guardian", True)
    cfg.dosage.enabled = flags.get("dosage", True) and cfg.guardian.enabled
    if "rebuild" in flags:
        cfg.replay.rebuild_from_origin = flags["rebuild"]
    if flags.get("kl") is False:
        cfg.lora.kl_weight = 0.0
    if "templates" in flags:
        cfg.replay.template_anchors = flags["templates"]
    if "budget" in flags:
        cfg.lora.budget_growth = flags["budget"]
    if "past_start" in flags:
        cfg.replay.past_repeat_start = flags["past_start"]
    if not name.startswith("hypnos"):
        cfg.lora.min_examples = equal_examples   # même effort d'entraînement qu'HYPNOS
    return cfg


def evaluate(backend: Backend, facts: list[dict], suite: list[dict], probe_field: str,
             threshold: float, context_fn=None) -> tuple[float, float]:
    def ask(q):
        prompt = context_fn(q) if context_fn else q
        return backend.generate(prompt, max_new_tokens=96, temperature=0.0)

    learn = sum(answer_recall(f[probe_field], f["correction"], ask(f[probe_field])) >= threshold for f in facts)
    keep = sum(any(normalize(a) in normalize(ask(s["prompt"])) for a in s["answers"]) for s in suite)
    return (learn / len(facts) if facts else 0.0), (keep / len(suite) if suite else 1.0)


def run(args):
    base = load_config(args.config)
    if args.backend:
        base.backend = args.backend
    if args.seed is not None:
        # Graine de la course : ordre d'entraînement, tirage du rejeu, rêves et ancres de gabarit.
        base.lora.seed = args.seed
        import random
        random.seed(args.seed)
        try:
            import torch
            torch.manual_seed(args.seed)
        except ImportError:
            pass
        print(f"Graine : {args.seed}", flush=True)
    root = Path(args.out)
    if root.exists() and args.fresh:
        shutil.rmtree(root)
    root.mkdir(parents=True, exist_ok=True)

    facts = [json.loads(l) for l in Path(args.facts).read_text(encoding="utf-8").splitlines() if l.strip()]
    by_day = defaultdict(list)
    for f in facts:
        by_day[f["day"]].append(f)
    days = sorted(by_day)[: args.days]
    suite = load_suite(base.guardian.retention_suite)
    anchors = load_anchor_prompts(base)

    total = Chrono()
    print(f"Début : {time.strftime('%H:%M:%S')}", flush=True)
    backend = make_backend(base)        # un seul chargement du modèle pour toutes les stratégies
    rows = []
    durations = {}
    for name in args.strategies:
        strat = Chrono()
        backend.load_adapter(None)
        seen: list[dict] = []
        if name == "rag":
            def ctx(q, seen=seen):
                top = sorted(seen, key=lambda f: similarity(q, f["prompt"] + " " + f["correction"]),
                             reverse=True)[: args.rag_k]
                notes = "\n".join(f"- {f['correction']}" for f in top)
                return f"Notes utiles :\n{notes}\n\nQuestion : {q}"
            for d in days:
                seen.extend(by_day[d])
                learn, keep = evaluate(backend, seen, suite, args.probe_field, base.guardian.learn_threshold, ctx)
                rows.append({"strategy": name, "day": d, "learning": learn, "retention": keep, "accepted": ""})
                print(f"[{name:12}] jour {d} · apprentissage {learn:.2f} · rétention {keep:.2f}")
            durations[name] = strat.elapsed()
            continue

        cfg = strategy_config(base, name, root, args.equal_examples)
        h = Hypnos(cfg, backend, suite)
        g = h.guardian
        print(f"[{name:12}] mode {'RECONSTRUCTION depuis l’origine' if cfg.replay.rebuild_from_origin else 'empilement'}"
              f" · part d'ancres {cfg.replay.anchor_share} · distillation KL "
              f"{'λ=' + str(cfg.lora.kl_weight) if cfg.lora.kl_weight > 0 else 'désactivée'}"
              f" · ancres de gabarit {'OUI (' + str(cfg.replay.template_share) + ' des ancres)' if cfg.replay.template_anchors else 'non'}"
              f" · budget {cfg.lora.night_budget} ({cfg.lora.budget_growth})"
              f" · révision anciens faits ×{cfg.replay.past_repeat_start} au départ",
              flush=True)
        print(f"[{name:12}] gardien {'CALIBRÉ' if g.calibrated else 'non calibré'} : perte max {g.max_drop} · "
              f"NLL max {g.max_nll} · dérive max {g.max_drift} · budget cumulé {cfg.guardian.max_total_drop}",
              flush=True)
        h.init_anchors(anchors, cache=args.cache)
        for d in days:
            day = Chrono()
            for f in by_day[d]:
                h.remember(f["prompt"], h.ask(f["prompt"]), correction=f["correction"], tags=f.get("tags", []))
            seen.extend(by_day[d])
            rep = h.sleep()
            learn, keep = evaluate(backend, seen, suite, args.probe_field, base.guardian.learn_threshold)
            acc = bool(rep.verdict and rep.verdict["accepted"])
            rows.append({"strategy": name, "day": d, "learning": learn, "retention": keep, "accepted": acc,
                         "minutes": round(day.elapsed() / 60, 1)})
            print(f"[{name:12}] jour {d} · apprentissage {learn:.2f} · rétention {keep:.2f} · "
                  f"{'adopté' if acc else 'rejeté'} · essais {len(rep.tries)} · "
                  f"souvenirs {rep.tries[-1]['episodes'] if rep.tries else 0}/{rep.selected} · dose ×{rep.lr_scale:.2f}"
                  + f" · ⏱ {day}"
                  + ("".join(f"\n      essai {x['try']} : {x['questions_lost']} questions perdues, dont "
                             f"{x['lost_contaminated']} avec un nom fictif · {x['contaminated']} réponses contaminées"
                             f" · ⏱ {fmt_duration(x.get('duration_s', 0))}"
                             + (f" → {x['remedy']}" if x.get("remedy") else "")
                             for x in rep.tries if "questions_lost" in x)),
                  flush=True)
        durations[name] = strat.elapsed()

    for name in args.strategies:
        durations.setdefault(name, None)
    out = root / "results.csv"
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["strategy", "day", "learning", "retention", "accepted", "minutes"],
                           restval="")
        w.writeheader(); w.writerows(rows)

    print("\nBilan final (dernier jour) :")
    print(f"{'stratégie':12} | apprentissage | rétention")
    for name in args.strategies:
        last = [r for r in rows if r["strategy"] == name][-1]
        dur = durations.get(name)
        print(f"{name:12} | {last['learning']:13.2f} | {last['retention']:.2f}"
              + (f"   (⏱ {fmt_duration(dur)})" if dur else ""))
    print(f"\nFin : {time.strftime('%H:%M:%S')} · durée totale : {total}")
    print(f"Résultats détaillés : {out}")
    return rows


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("-c", "--config", default="configs/default.yaml")
    p.add_argument("--backend", choices=["hf", "mock"])
    p.add_argument("--facts", default="data/monde_fictif.jsonl")
    p.add_argument("--days", type=int, default=30)
    p.add_argument("--strategies", nargs="+", default=["hypnos", "naive", "rag"],
                   choices=list(STRATEGIES) + ["rag"])
    p.add_argument("--probe-field", default="probe", choices=["probe", "prompt"])
    p.add_argument("--rag-k", type=int, default=3)
    p.add_argument("--cache", default="runs/anchors_cache.json", help="cache des réponses d'origine aux ancres")
    p.add_argument("--seed", type=int, help="graine aléatoire de la course (pour des répétitions indépendantes)")
    p.add_argument("--equal-examples", type=int, default=160,
                   help="taille minimale du lot des ablations, pour un effort égal à HYPNOS (0 = désactivé)")
    p.add_argument("--out", default="runs/experience")
    p.add_argument("--fresh", action="store_true", help="efface les résultats précédents")
    return run(p.parse_args(argv))


if __name__ == "__main__":
    main()
