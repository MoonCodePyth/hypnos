"""Ligne de commande : hypnos init | chat | teach | sleep | status | rollback."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .backend import make_backend
from .config import load_config
from .cycle import Hypnos
from .replay import load_anchor_prompts

HELP_CHAT = """Commandes pendant la discussion :
  /corrige <bonne réponse>   corrige la dernière réponse (souvenir prioritaire)
  /+  ou  /-                 note la dernière réponse (bonne / mauvaise)
  /dors                      lance une nuit de sommeil
  /quitte                    sortir
"""


def _open(args) -> Hypnos:
    cfg = load_config(args.config, **({"home": args.home} if args.home else {}))
    if args.backend:
        cfg.backend = args.backend
    return Hypnos(cfg, make_backend(cfg))


def cmd_init(args):
    h = _open(args)
    n = h.init_anchors(load_anchor_prompts(h.cfg))
    print(f"Dossier {h.home} prêt. {n} ancres photographiées sur le modèle d'origine.")


def cmd_chat(args):
    h = _open(args)
    print(HELP_CHAT)
    last = None
    while True:
        try:
            line = input("vous › ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not line:
            continue
        if line == "/quitte":
            break
        if line == "/dors":
            print(h.sleep().summary())
            continue
        if line.startswith("/corrige ") and last:
            h.remember(last[0], last[1], correction=line[len("/corrige "):].strip())
            print("  ✍️  souvenir noté, il sera consolidé cette nuit.")
            continue
        if line in ("/+", "/-") and last:
            h.remember(last[0], last[1], score=1.0 if line == "/+" else -1.0)
            print("  noté.")
            continue
        answer = h.ask(line)
        last = (line, answer)
        print(f"hypnos › {answer}")


def cmd_teach(args):
    h = _open(args)
    if args.file:
        n = 0
        for raw in Path(args.file).read_text(encoding="utf-8").splitlines():
            if raw.strip():
                d = json.loads(raw)
                resp = h.ask(d["prompt"]) if args.ask else ""
                h.remember(d["prompt"], resp, correction=d["correction"], tags=d.get("tags", []))
                n += 1
        print(f"{n} souvenirs ajoutés au journal.")
    else:
        resp = h.ask(args.prompt) if args.ask else ""
        h.remember(args.prompt, resp, correction=args.correction)
        print("Souvenir ajouté au journal.")


def cmd_sleep(args):
    h = _open(args)
    for _ in range(args.nights):
        print(h.sleep(dry_run=args.dry_run).summary())


def cmd_status(args):
    h = _open(args)
    s = h.state
    ok = sum(x["accepted"] for x in s.history)
    print(f"Nuits : {s.night} ({ok} adoptées) · cerveau actuel : {s.current_adapter or 'modèle d’origine'}")
    print(f"Souvenirs en attente : {len(h.journal.pending())} · mémoire longue : {len(h.replay.items)} éléments")


def cmd_rollback(args):
    h = _open(args)
    print(f"Retour au cerveau : {h.rollback(args.night) or 'modèle d’origine'}")


def main(argv=None):
    p = argparse.ArgumentParser(prog="hypnos", description="Un LLM qui apprend en dormant.")
    p.add_argument("-c", "--config", default="configs/default.yaml")
    p.add_argument("--home", help="dossier de travail (remplace celui de la config)")
    p.add_argument("--backend", choices=["hf", "mock"])
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("init", help="prépare le dossier et photographie les ancres").set_defaults(fn=cmd_init)
    sub.add_parser("chat", help="discuter (le jour)").set_defaults(fn=cmd_chat)
    t = sub.add_parser("teach", help="ajouter des souvenirs corrigés")
    t.add_argument("--prompt"); t.add_argument("--correction")
    t.add_argument("--file", help="JSONL : {prompt, correction}")
    t.add_argument("--ask", action="store_true", help="enregistrer aussi la réponse actuelle du modèle")
    t.set_defaults(fn=cmd_teach)
    s = sub.add_parser("sleep", help="dormir (la nuit)")
    s.add_argument("-n", "--nights", type=int, default=1)
    s.add_argument("--dry-run", action="store_true")
    s.set_defaults(fn=cmd_sleep)
    sub.add_parser("status").set_defaults(fn=cmd_status)
    r = sub.add_parser("rollback"); r.add_argument("night", type=int); r.set_defaults(fn=cmd_rollback)

    args = p.parse_args(argv)
    if args.cmd == "teach" and not args.file and not (args.prompt and args.correction):
        p.error("teach : donnez --file, ou --prompt et --correction")
    args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
