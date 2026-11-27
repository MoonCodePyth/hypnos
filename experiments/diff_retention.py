"""Contamination par gabarit : analyser des adaptateurs DÉJÀ entraînés, sans réentraîner.

Pour chaque adaptateur : les questions de culture générale qui ont changé (ancienne et nouvelle
réponse), et les termes du monde fictif qui s'y sont glissés.

  python experiments/diff_retention.py -c configs/rx7700xt.yaml --run runs/v07/hypnos

Sans --adapters, analyse tous les dossiers de <run>/nightmares et <run>/adapters.
Écrit <run>/retention_diff.json.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hypnos.backend import make_backend  # noqa: E402
from hypnos.config import load_config  # noqa: E402
from hypnos.timing import Chrono  # noqa: E402
from hypnos.contamination import fictional_vocabulary, retention_diff  # noqa: E402
from hypnos.guardian import Guardian, load_suite  # noqa: E402


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main(argv=None):
    _chrono = Chrono()
    p = argparse.ArgumentParser()
    p.add_argument("-c", "--config", default="configs/rx7700xt.yaml")
    p.add_argument("--backend", choices=["hf", "mock"])
    p.add_argument("--run", required=True, help="dossier d'une stratégie, ex. runs/v07/hypnos")
    p.add_argument("--adapters", nargs="*", help="adaptateurs précis (sinon : tous ceux du run)")
    p.add_argument("--facts", default="data/monde_fictif.jsonl")
    p.add_argument("--cache", default="runs/anchors_cache.json")
    args = p.parse_args(argv)

    cfg = load_config(args.config)
    if args.backend:
        cfg.backend = args.backend
    run = Path(args.run)
    adapters = args.adapters or sorted(str(d) for sub in ("nightmares", "adapters")
                                       for d in (run / sub).glob("*") if d.is_dir())
    if not adapters:
        sys.exit(f"Aucun adaptateur trouvé dans {run}/nightmares ou {run}/adapters")

    suite = load_suite(cfg.guardian.retention_suite)
    facts = [json.loads(l) for l in Path(args.facts).read_text(encoding="utf-8").splitlines() if l.strip()]
    ref = [f"{i['prompt']} {' '.join(i['answers'])}" for i in suite]
    cache = Path(args.cache)
    if cache.exists():
        data = json.loads(cache.read_text(encoding="utf-8"))
        if data.get("backend") == cfg.backend:
            ref += [f"{q} {a}" for q, a in data["answers"].items()]
    terms, proper = fictional_vocabulary([f"{f['prompt']} {f['correction']}" for f in facts], ref)
    log(f"Vocabulaire fictif : {len(terms)} termes, dont {len(proper)} noms propres "
        f"({', '.join(sorted(proper)[:12])}…)")

    backend = make_backend(cfg)
    cfg.guardian.calibration_file = ""
    g = Guardian(cfg.guardian, backend, suite)
    log("Examen du modèle d'origine…")
    backend.load_adapter(None)
    base = g.retention_detail()

    results = {}
    for a in adapters:
        log(f"Examen de {a}…")
        backend.load_adapter(a)
        d = retention_diff(base, g.retention_detail(), terms, proper)
        backend.load_adapter(None)
        results[a] = d
        print(f"\n=== {a} : {d['lost']} perdues · {d['gained']} gagnées · "
              f"{d['contaminated']} réponses avec un nom fictif ({d['lost_contaminated']} parmi les perdues)")
        for c in d["changed"]:
            mark = "❌" if c["ok_before"] and not c["ok_after"] else ("✅" if c["ok_after"] and not c["ok_before"] else "⚠️")
            fict = f"   ← FICTIF : {', '.join(c['fictional_proper_nouns'])}" if c["fictional_proper_nouns"] else ""
            print(f"{mark} {c['question']}{fict}")
            print(f"     avant : {c['before'][:150]!r}")
            print(f"     après : {c['after'][:150]!r}")

    out = run / "retention_diff.json"
    out.write_text(json.dumps({"fictional_proper_nouns": sorted(proper), "results": results},
                              ensure_ascii=False, indent=2), encoding="utf-8")
    total_lost = sum(r["lost"] for r in results.values())
    total_cont = sum(r["lost_contaminated"] for r in results.values())
    print("\n" + "=" * 80)
    print(f"BILAN : {total_lost} questions perdues au total, dont {total_cont} avec un nom fictif "
          f"dans la nouvelle réponse ({(100 * total_cont / total_lost) if total_lost else 0:.0f} %).")
    print("→ contamination par gabarit CONFIRMÉE" if total_lost and total_cont / total_lost >= 0.3
          else "→ contamination par gabarit NON confirmée (les pertes ne contiennent pas de noms fictifs)")
    print(f"Détails : {out}")
    print(f"Durée totale : {_chrono}")
    return results


if __name__ == "__main__":
    main()
