"""Vérifie la génération par lots (batched) AVANT un vrai run : mêmes réponses ? plus rapide ?

    python experiments/check_batch.py -c configs/rx7700xt.yaml --n 32

Compare, sur le modèle d'origine :
  1. generate() une question à la fois  vs  generate_batch()  (réponses, justesse, durée)
  2. nll() une à la fois                vs  nll_batch()       (écart maximal, durée)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hypnos.backend import make_backend          # noqa: E402
from hypnos.config import load_config            # noqa: E402
from hypnos.text import normalize                # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("-c", "--config", default="configs/rx7700xt.yaml")
    p.add_argument("--n", type=int, default=32, help="nombre de questions de culture générale")
    p.add_argument("--batch", type=int, default=None, help="taille de lot (défaut : celle de la config)")
    args = p.parse_args()

    cfg = load_config(args.config)
    if args.batch:
        cfg.model.gen_batch_size = args.batch
    suite = [json.loads(l) for l in Path(cfg.guardian.retention_suite).read_text(encoding="utf-8").splitlines()
             if l.strip()][: args.n]
    prompts = [s["prompt"] for s in suite]
    tokens = cfg.guardian.max_new_tokens
    b = make_backend(cfg)
    print(f"Modèle : {cfg.model.name} · lot de {cfg.model.gen_batch_size} · {len(prompts)} questions")

    b.generate(prompts[0], max_new_tokens=8)                       # échauffement du GPU
    t0 = time.time()
    single = [b.generate(q, max_new_tokens=tokens) for q in prompts]
    t_single = time.time() - t0
    t0 = time.time()
    batched = b.generate_batch(prompts, max_new_tokens=tokens)
    t_batch = time.time() - t0

    def ok(item, ans):
        return any(normalize(a) in normalize(ans) for a in item["answers"])

    same = sum(x == y for x, y in zip(single, batched))
    ok_single = sum(ok(s, a) for s, a in zip(suite, single))
    ok_batch = sum(ok(s, a) for s, a in zip(suite, batched))
    print("\n1. GÉNÉRATION")
    print(f"   une à une : {t_single:6.1f} s · justes {ok_single}/{len(suite)}")
    print(f"   par lots  : {t_batch:6.1f} s · justes {ok_batch}/{len(suite)}  → ×{t_single / max(t_batch, 1e-6):.1f} plus rapide")
    print(f"   réponses identiques mot pour mot : {same}/{len(suite)}")
    for s, x, y in zip(suite, single, batched):
        if ok(s, x) != ok(s, y):
            print(f"   ⚠ justesse différente : {s['prompt'][:60]}\n      une à une : {x[:80]}\n      par lots  : {y[:80]}")

    pairs = [(q, a) for q, a in zip(prompts, single)]
    t0 = time.time()
    n1 = [b.nll(q, a) for q, a in pairs]
    t_n1 = time.time() - t0
    t0 = time.time()
    n2 = b.nll_batch(pairs)
    t_n2 = time.time() - t0
    gap = max(abs(x - y) for x, y in zip(n1, n2))
    print("\n2. NLL")
    print(f"   une à une : {t_n1:6.1f} s · par lots : {t_n2:6.1f} s → ×{t_n1 / max(t_n2, 1e-6):.1f}")
    print(f"   écart maximal : {gap:.4f}  (attendu < 0.02 : simple bruit numérique du bf16)")

    flips = sum(ok(s, x) != ok(s, y) for s, x, y in zip(suite, single, batched))
    print(f"\n   bascules juste↔faux : {flips}/{len(suite)} · biais net : {ok_batch - ok_single:+d}")
    # Ce qui compte pour le guardian : pas de biais net (le lot ne rend pas le modèle « plus bête »)
    # et peu de bascules (bruit). Il compare toujours avant/après avec la même méthode.
    verdict = abs(ok_batch - ok_single) <= max(1, round(0.02 * len(suite))) and flips <= max(2, round(0.04 * len(suite))) and gap < 0.05
    print("\nVERDICT :", "OK, on peut lancer un run en batched" if verdict
          else "écart trop grand : garder gen_batch_size: 1 et m'envoyer cette sortie")


if __name__ == "__main__":
    main()
