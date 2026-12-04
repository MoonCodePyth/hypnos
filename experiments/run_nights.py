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
  hypnos_v14      hypnos_sqrt_x2 + corrections v1.4 : ancres protégées, révision plafonnée à ×4,
                  plancher d'exemples par ancien fait, pas de dose qui fond, remède anti-contamination
  hypnos_v14_maj  hypnos_v14 + remplacement : une correction plus récente d'un même sujet efface l'ancienne
  hypnos_v17      hypnos_v14 + le gardien COMPTE les confusions entre faits voisins (suivi seulement)
  hypnos_v17_strict  hypnos_v17 + nuit refusée si les confusions montent de 3 ou plus
  hypnos_v15      hypnos_v14 + rêves contrastifs entre souvenirs voisins (anti-confusion)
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
from hypnos.text import answer_recall, common_keys, fact_hit, key_pool, normalize, similarity  # noqa: E402

STRATEGIES = {
    "hypnos": {},
    "hypnos_stack": {"rebuild": False},
    "hypnos_rebuild": {"rebuild": True},
    "hypnos_nokl": {"kl": False},
    "hypnos_tpl": {"templates": True},
    "hypnos_sqrt": {"templates": True, "budget": "sqrt"},
    "hypnos_sqrt_x2": {"templates": True, "budget": "sqrt", "past_start": 2},
    "hypnos_v14": {"templates": True, "budget": "sqrt", "past_start": 2, "v14": True},
    "hypnos_v14_maj": {"templates": True, "budget": "sqrt", "past_start": 2, "v14": True, "supersede": True},
    "hypnos_v17": {"templates": True, "budget": "sqrt", "past_start": 2, "v14": True, "watch": 0},
    "hypnos_v17_strict": {"templates": True, "budget": "sqrt", "past_start": 2, "v14": True, "watch": 3},
    "hypnos_v15": {"templates": True, "budget": "sqrt", "past_start": 2, "v14": True, "v15": True},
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
    if flags.get("v14"):
        cfg.replay.protect_anchors = True
        cfg.replay.max_past_repeat = 4
        cfg.lora.fact_exposure = max(cfg.lora.fact_exposure, 6)
        cfg.dosage.carry_rejected = False
        cfg.dosage.contamination_remedy = max(cfg.dosage.contamination_remedy, 3)
    if flags.get("v15"):
        cfg.replay.contrastive = True
    if flags.get("supersede"):
        cfg.replay.supersede = True
    if "watch" in flags:
        cfg.guardian.watch_confusions = True
        cfg.guardian.max_confusion_rise = flags["watch"]
    if not name.startswith("hypnos"):
        cfg.lora.min_examples = equal_examples   # même effort d'entraînement qu'HYPNOS
    return cfg


def evaluate(backend: Backend, facts: list[dict], suite: list[dict], probe_field: str,
             threshold: float, context_fn=None, detail: list | None = None,
             keyinfo: tuple | None = None) -> tuple[float, float]:
    """Apprentissage (questions reformulées sur tous les faits vus) et rétention (culture générale).
    Génération par lots ; si `detail` est une liste, on y ajoute le résultat fait par fait."""
    def prompts(qs):
        return [context_fn(q) if context_fn else q for q in qs]
    fact_qs = [f[probe_field] for f in facts]
    outs = backend.generate_batch(prompts(fact_qs), max_new_tokens=96, temperature=0.0) if facts else []
    hits = [answer_recall(q, f["correction"], o) >= threshold for q, f, o in zip(fact_qs, facts, outs)]
    if detail is not None:
        common, pool = keyinfo if keyinfo else (set(), set())
        detail.extend({"fact_day": f.get("day", ""), "probe": q, "hit": int(h),
                       "hit_keys": int(fact_hit(q, f["correction"], o, common=common, pool=pool)),
                       "answer": o[:160]}
                      for f, q, h, o in zip(facts, fact_qs, hits, outs))
    s_outs = backend.generate_batch(prompts([s["prompt"] for s in suite]), max_new_tokens=96,
                                    temperature=0.0) if suite else []
    keep = sum(any(normalize(a) in normalize(o) for a in s["answers"]) for s, o in zip(suite, s_outs))
    return (sum(hits) / len(facts) if facts else 0.0), (keep / len(suite) if suite else 1.0)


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
    _common = common_keys(facts, args.probe_field)
    keyinfo = (_common, key_pool(facts, args.probe_field, _common))   # v1.4.1 : score par clés
    suite = load_suite(base.guardian.retention_suite)
    anchors = load_anchor_prompts(base)

    total = Chrono()
    print(f"Début : {time.strftime('%H:%M:%S')}", flush=True)
    backend = make_backend(base)        # un seul chargement du modèle pour toutes les stratégies
    rows = []
    version_rows: list[dict] = []   # v1.6 : quelle version de chaque sujet mis à jour
    fact_rows: list[dict] = []      # détail fait par fait, nuit par nuit (diagnostic du plafond)
    durations = {}
    for name in args.strategies:
        strat = Chrono()
        backend.load_adapter(None)
        seen: list[dict] = []
        history: dict = {}             # v1.6 : versions successives de chaque sujet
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
              f" · révision anciens faits ×{cfg.replay.past_repeat_start} au départ"
              + (f" · v1.4 : ancres protégées, révision ≤ ×{cfg.replay.max_past_repeat}, "
                 f"≥ {cfg.lora.fact_exposure} ex./ancien fait, dose non cumulée, anti-contamination ≥ "
                 f"{cfg.dosage.contamination_remedy}" if cfg.replay.protect_anchors else "")
              + (f" · v1.7 : gardien des confusions ({'refus si +' + str(cfg.guardian.max_confusion_rise) if cfg.guardian.max_confusion_rise else 'suivi seulement'})"
                 if cfg.guardian.watch_confusions else "")
              + (f" · v1.5 : rêves contrastifs ({cfg.replay.contrast_neighbours} voisin/souvenir + confusions "
                 f"observées, {cfg.replay.contrast_share:.0%} de la révision)" if cfg.replay.contrastive else ""),
              flush=True)
        print(f"[{name:12}] gardien {'CALIBRÉ' if g.calibrated else 'non calibré'} : perte max {g.max_drop} · "
              f"NLL max {g.max_nll} · dérive max {g.max_drift} · budget cumulé {cfg.guardian.max_total_drop}",
              flush=True)
        h.init_anchors(anchors, cache=args.cache)
        for d in days:
            day = Chrono()
            for f in by_day[d]:
                h.remember(f["prompt"], h.ask(f["prompt"]), correction=f["correction"], tags=fact_tags(f))
            add_seen(seen, by_day[d], history)
            rep = h.sleep()
            detail: list[dict] = []
            learn, keep = evaluate(backend, seen, suite, args.probe_field, base.guardian.learn_threshold,
                                   detail=detail, keyinfo=keyinfo)
            learn_keys = sum(x["hit_keys"] for x in detail) / len(detail) if detail else 0.0
            fact_rows.extend({"strategy": name, "night": d, **x} for x in detail)
            tally, vrows = version_tally(seen, detail, history)
            version_rows.extend({"strategy": name, "night": d, **x} for x in vrows)
            acc = bool(rep.verdict and rep.verdict["accepted"])
            conf_after = rep.tries[-1].get("confusions") if rep.tries else None
            rows.append({"strategy": name, "day": d, "learning": learn, "learning_keys": round(learn_keys, 4),
                         "retention": keep, "accepted": acc, "minutes": round(day.elapsed() / 60, 1),
                         "confusions": "" if conf_after is None else conf_after})
            print(f"[{name:12}] jour {d} · apprentissage {learn:.2f} (clés {learn_keys:.2f}) · rétention {keep:.2f} · "
                  f"{'adopté' if acc else 'rejeté'} · essais {len(rep.tries)} · "
                  f"souvenirs {rep.tries[-1]['episodes'] if rep.tries else 0}/{rep.selected} · dose ×{rep.lr_scale:.2f}"
                  + (f" · paires contrastives {rep.contrast_pairs} (dont {rep.contrast_observed} confusions)"
                     if cfg.replay.contrastive else "")
                  + (f" · confusions {rep.confusions_before} → {conf_after}" if conf_after is not None else "")
                  + fmt_tally(tally) + f" · ⏱ {day}"
                  + ("".join(f"\n      essai {x['try']} : {x['questions_lost']} questions perdues, dont "
                             f"{x['lost_contaminated']} avec un nom fictif · {x['contaminated']} réponses contaminées"
                             f" · ⏱ {fmt_duration(x.get('duration_s', 0))}"
                             + (f" · confusions {x['confusions']}" if x.get("confusions") is not None else "")
                             + (f" → {x['remedy']}" if x.get("remedy") else "")
                             for x in rep.tries if "questions_lost" in x)),
                  flush=True)
        durations[name] = strat.elapsed()

    for name in args.strategies:
        durations.setdefault(name, None)
    out = root / "results.csv"
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["strategy", "day", "learning", "learning_keys", "retention", "accepted", "minutes", "confusions"],
                           restval="")
        w.writeheader(); w.writerows(rows)
    if fact_rows:
        with (root / "facts_detail.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["strategy", "night", "fact_day", "probe", "hit", "hit_keys", "answer"])
            w.writeheader(); w.writerows(fact_rows)

    if version_rows:
        with (root / "versions.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["strategy", "night", "topic", "version", "answer"])
            w.writeheader(); w.writerows(version_rows)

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


# --- v1.6 : corrections qui se contredisent (« topic » = même sujet, une version plus récente) -------

def fact_tags(f: dict) -> list[str]:
    return list(f.get("tags", [])) + ([f"topic:{f['topic']}"] if f.get("topic") else [])


def add_seen(seen: list[dict], new: list[dict], history: dict) -> None:
    """Ajoute les faits du jour. Un fait d'un sujet déjà vu REMPLACE l'ancien dans l'évaluation :
    la vérité a changé, on attend désormais la nouvelle version (pour toutes les stratégies)."""
    for f in new:
        t = f.get("topic")
        if t:
            history.setdefault(t, []).append(f)
            seen[:] = [g for g in seen if g.get("topic") != t]
        seen.append(f)


def _has(answer: str, keys: list[str]) -> bool:
    a = normalize(answer.replace(".", ","))
    return any(normalize(k) in a for k in keys)


def version_tally(seen: list[dict], detail: list[dict], history: dict) -> tuple[dict, list[dict]]:
    """Pour chaque sujet mis à jour : le modèle donne-t-il la nouvelle version, l'ancienne, un mélange ?"""
    by_probe = {x["probe"]: x["answer"] for x in detail}
    counts = {"nouvelle": 0, "ancienne": 0, "mélange": 0, "rien": 0}
    rows = []
    for t, versions in history.items():
        if len(versions) < 2 or versions[-1] not in seen:
            continue
        cur = versions[-1]
        ans = by_probe.get(cur.get("probe") or cur["prompt"], "")
        new_ok = _has(ans, cur.get("keys", []))
        old_ok = any(_has(ans, v.get("keys", [])) for v in versions[:-1])
        v = "mélange" if new_ok and old_ok else "nouvelle" if new_ok else "ancienne" if old_ok else "rien"
        counts[v] += 1
        rows.append({"topic": t, "version": v, "answer": ans[:160]})
    return counts, rows


def fmt_tally(c: dict) -> str:
    n = sum(c.values())
    return (f" · mises à jour ({n}) : {c['nouvelle']} nouvelle, {c['ancienne']} ancienne, "
            f"{c['mélange']} mélange, {c['rien']} rien") if n else ""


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
