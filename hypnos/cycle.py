"""Le cycle de sommeil complet : trier → rêver → réviser → consolider → examiner."""

from __future__ import annotations

import copy
import csv
import json
import shutil
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .backend import Backend, Example
from .config import HypnosConfig
from .dreams import DreamWeaver
from .contamination import fictional_vocabulary, retention_diff
from .contrast import contrast_examples, count_confusions, find_pairs
from .guardian import Guardian, Measure, Verdict
from .hippocampus import Hippocampus
from .journal import Episode, Journal
from .templates import TemplateAnchors
from .replay import ReplayBuffer, build_anchors


@dataclass
class State:
    night: int = 0
    current_adapter: str | None = None
    lr_scale: float = 1.0          # dose apprise au fil des nuits (dosage automatique)
    origin_retention: float | None = None   # culture générale du modèle d'origine (budget cumulé)
    history: list[dict] = field(default_factory=list)

    @classmethod
    def load(cls, path: Path) -> "State":
        if path.exists():
            return cls(**json.loads(path.read_text(encoding="utf-8")))
        return cls()

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(asdict(self), ensure_ascii=False, indent=2), encoding="utf-8")


@dataclass
class NightReport:
    night: int
    started: float
    duration_s: float = 0.0
    pending: int = 0
    selected: int = 0
    dreams: int = 0
    replayed: int = 0
    trained_on: int = 0
    adapter: str | None = None
    verdict: dict | None = None
    tries: list[dict] = field(default_factory=list)
    template_anchors_created: int = 0
    contrast_pairs: int = 0          # v1.5
    contrast_observed: int = 0       # v1.5 : dont confusions réellement observées
    confusions_before: int = 0       # v1.7 : souvenirs confondus par le cerveau de la veille
    lr_scale: float = 1.0
    note: str = ""

    def summary(self) -> str:
        if self.verdict is None:
            return f"Nuit {self.night} : {self.note}"
        v = self.verdict
        state = "✅ ADOPTÉ" if v["accepted"] else "❌ REJETÉ (cauchemar)"
        essais = f" après {len(self.tries)} essais" if len(self.tries) > 1 else ""
        return (f"Nuit {self.night} — {state}{essais}\n"
                f"  souvenirs {self.selected}/{self.pending} · rêves {self.dreams} · rejeu {self.replayed}\n"
                f"  apprentissage {v['learning_before']:.2f} → {v['learning_after']:.2f} · "
                f"rétention {v['retention_before']:.2f} → {v['retention_after']:.2f} · dérive {v['drift']:.3f}\n"
                f"  " + " ; ".join(v["reasons"]))


class Hypnos:
    """Assemble toutes les pièces autour d'un dossier de travail (`cfg.home`)."""

    def __init__(self, cfg: HypnosConfig, backend: Backend, suite: list[dict] | None = None):
        self.cfg = cfg
        self.backend = backend
        self.home = cfg.home_path
        for d in ("adapters", "nightmares", "reports"):
            (self.home / d).mkdir(parents=True, exist_ok=True)
        self.state_path = self.home / "state.json"
        self.state = State.load(self.state_path)
        self.journal = Journal(self.home / "journal.jsonl")
        self.replay = ReplayBuffer(self.home / "replay.json", cfg.replay.capacity, seed=cfg.lora.seed,
                                   anchor_share=cfg.replay.anchor_share)
        self.hippocampus = Hippocampus(cfg.hippocampus, backend)
        self.weaver = DreamWeaver(cfg.dreams, backend)
        self.guardian = Guardian(cfg.guardian, backend, suite)
        self.templates = TemplateAnchors(self.home / "template_anchors.json", backend,
                                         [i["prompt"] for i in self.guardian.suite], cfg.replay.templates_per_fact)
        if self.state.current_adapter:
            backend.load_adapter(self.state.current_adapter)

    # -- le jour -----------------------------------------------------------
    def ask(self, prompt: str) -> str:
        return self.backend.generate(prompt)

    def remember(self, prompt: str, response: str, correction: str | None = None,
                 score: float | None = None, tags: list[str] | None = None) -> Episode:
        ep = self.journal.append(Episode(prompt, response, correction, score, tags or []))
        if self.cfg.replay.supersede:
            self.supersede(ep)
        return ep

    def supersede(self, new: Episode) -> int:
        """v1.6 — Une correction plus récente REMPLACE les anciennes du même sujet (tag « topic:… »).

        Les anciens épisodes sortent du journal actif, et leurs souvenirs (épisode, rêves, révisions)
        sortent de la mémoire longue. Comme le LoRA est reconstruit depuis l'origine chaque nuit,
        l'ancienne version n'est plus du tout entraînée dès la nuit suivante : pas de mélange.
        Renvoie le nombre d'épisodes remplacés."""
        topics = {t for t in new.tags if t.startswith("topic:")}
        if not topics:
            return 0
        old = [e for e in self.journal.all()
               if e.id != new.id and not e.superseded and topics & set(e.tags)]
        if not old:
            return 0
        for e in old:
            e.superseded, e.dropped = True, True
        self.journal.update(old)
        targets = {e.target for e in old if e.target}
        explain = {f"Explique-moi : {e.prompt}" for e in old}
        self.replay.items = [x for x in self.replay.items
                             if x.source == "anchor" or (x.target not in targets and x.prompt not in explain)]
        self.replay.save()
        return len(old)

    def init_anchors(self, prompts: list[str], cache: str | Path | None = None) -> int:
        """À faire une fois, avec le modèle d'origine, avant la première nuit.
        `cache` : fichier JSON réutilisé d'un lancement à l'autre (même modèle, mêmes questions)."""
        if self.replay.anchors():
            return 0
        cached = {}
        if cache and Path(cache).exists():
            data = json.loads(Path(cache).read_text(encoding="utf-8"))
            if data.get("model") == self.cfg.model.name and data.get("backend") == self.cfg.backend:
                cached = data["answers"]
        todo = [p for p in prompts if p not in cached]
        for ex in build_anchors(self.backend, todo):
            cached[ex.prompt] = ex.target
        if cache and todo:
            Path(cache).parent.mkdir(parents=True, exist_ok=True)
            Path(cache).write_text(json.dumps({"model": self.cfg.model.name, "backend": self.cfg.backend,
                                              "answers": cached},
                                              ensure_ascii=False, indent=0), encoding="utf-8")
        anchors = [Example(p, cached[p], "anchor", 0) for p in prompts]
        self.replay.add(anchors)
        self.replay.save()
        return len(anchors)

    # -- la nuit -----------------------------------------------------------
    def prepare(self, pending: list[Episode], night: int) -> tuple[list[Episode], list[list[Example]]]:
        """Tri (hippocampe) puis rêves. Renvoie les épisodes retenus, du plus au moins important,
        et pour chacun son groupe d'exemples : [souvenir d'origine, rêve 1, rêve 2, ...]."""
        chosen = self.hippocampus.select(pending, self.replay.texts())
        episodes = [c.episode for c in chosen]
        groups = [[Example(e.prompt, e.target, "episode", night)] + self.weaver.dream(e, night)
                  if self.cfg.dreams.enabled else [Example(e.prompt, e.target, "episode", night)]
                  for e in episodes]
        return episodes, groups

    def sleep(self, dry_run: bool = False) -> NightReport:
        night = self.state.night + 1
        rep = NightReport(night=night, started=time.time())
        pending = self.journal.pending()
        rep.pending = len(pending)
        if not pending:
            rep.note = "nuit sans rêve (aucun souvenir à consolider)"
            return self._finish(rep, dry_run)

        episodes, groups = self.prepare(pending, night)
        rep.selected = len(episodes)
        rep.dreams = sum(len(g) - 1 for g in groups)
        if not episodes:
            rep.note = "aucun souvenir assez marquant cette nuit"
            return self._finish(rep, dry_run)
        if dry_run:
            fresh = [x for g in groups for x in g]
            rep.trained_on = len(fresh) + int(len(fresh) * self.cfg.replay.ratio)
            rep.note = "simulation : rien n'a été entraîné"
            return self._finish(rep, dry_run=True)

        anchors = self.replay.exam_anchors()          # ancres cachées : jamais révisées
        if not getattr(self.guardian, "references", None):
            if self.state.current_adapter is None:      # références = réponses du modèle d'ORIGINE
                self.guardian.capture_references(self.home / "retention_refs.json")
            elif (self.home / "retention_refs.json").exists():
                self.guardian.capture_references(self.home / "retention_refs.json")
        before_all = self.guardian.measure([g[0] for g in groups], anchors)
        if self.state.origin_retention is None and self.state.current_adapter is None:
            self.state.origin_retention = before_all.retention
        # Souvenirs déjà consolidés : à réapprendre (mode reconstruction) et à protéger (gardien).
        rebuild = self.cfg.replay.rebuild_from_origin
        past_originals, past_examples = self.replay.consolidated(self.cfg.replay.dreams_per_memory)
        past_before, past_answers = (self.guardian.learning_detail(past_originals) if past_originals
                                     else (None, []))
        watch = self.cfg.guardian.watch_confusions and bool(past_originals)
        conf_before = count_confusions(past_originals, past_answers) if watch else []
        rep.confusions_before = len(conf_before)
        contrast: list[Example] = []
        if self.cfg.replay.contrastive and past_originals:
            # v1.5 : paires de souvenirs voisins (confusions observées sur l'ancien cerveau + questions proches)
            memories = past_originals + [g[0] for g in groups]
            pairs, observed = find_pairs(memories, dict(zip((p.prompt for p in past_originals), past_answers)),
                                         self.cfg.replay.contrast_neighbours)
            contrast = contrast_examples(pairs, night)
            rep.contrast_pairs, rep.contrast_observed = len(pairs), observed
        vocab = self.fictional_vocabulary()
        tpl_pool: list[Example] = []
        tpl_share = 0.0
        if self.cfg.replay.template_anchors and self.cfg.replay.enabled:
            rep.template_anchors_created = self.templates.ensure([e.prompt for e in episodes], vocab[0])
            tpl_pool, tpl_share = self.templates.pool(), self.cfg.replay.template_share
        dz = self.cfg.dosage
        scale = self.state.lr_scale if dz.enabled else 1.0
        n = len(episodes)
        past_mult = max(1, self.cfg.replay.past_repeat_start)   # révisions des anciens faits (doublées si oubli)
        past_boost = 1.0                      # v1.4 : exemples en plus par ancien fait, quand la révision est plafonnée
        night_start_scale = scale
        verdict: Verdict | None = None
        candidate = None

        # Dosage automatique : si la nuit fait oublier, on la recommence plus doucement.
        for t in range(dz.max_tries if dz.enabled else 1):
            t_try = time.time()
            fresh = [x for g in groups[:n] for x in g]
            originals = [g[0] for g in groups[:n]]
            if not self.cfg.replay.enabled:
                replayed = []
            elif rebuild and self.cfg.lora.night_budget > 0:
                # Budget constant : chaque nuit voit le même nombre d'exemples, en une passe.
                fresh, replayed = self._budget_batch(fresh, past_examples, past_mult, tpl_pool, tpl_share,
                                                     n_facts=n + len(past_originals),
                                                     n_old=len(past_originals), past_boost=past_boost,
                                                     contrast=contrast)
            elif rebuild:
                # LoRA neuf : on réapprend TOUS les souvenirs consolidés + la culture générale.
                past = past_examples * past_mult
                k = int((len(fresh) + len(past)) * self.cfg.replay.ratio)
                replayed = past + self.replay.sample_anchors(k, tpl_pool, tpl_share)
            else:
                replayed = self.replay.sample(int(len(fresh) * self.cfg.replay.ratio), tpl_pool, tpl_share)
            # score « avant » mesuré avec l'ANCIEN cerveau, sur les souvenirs de cet essai
            before = Measure(before_all.retention, self.guardian_learning_before(before_all, groups, n),
                             before_all.anchor_nll, before_all.retention_nll, before_all.retention_answers)
            lora = copy.deepcopy(self.cfg.lora)
            lora.lr *= scale
            if rebuild and lora.night_budget > 0:
                lora.epochs = 1                       # le budget contient déjà les répétitions
            out_dir = str(self.home / "adapters" / f"night_{night:04d}_t{t + 1}")
            batch = fresh + replayed
            if lora.min_examples and len(batch) < lora.min_examples:
                batch = (batch * (lora.min_examples // len(batch) + 1))[: lora.min_examples]
            init = None if rebuild else self.state.current_adapter
            candidate = self.backend.train(batch, out_dir, init, lora)
            self.backend.load_adapter(candidate)
            after = self.guardian.measure(originals, anchors)
            verdict = self.guardian.judge(before, after, self.state.origin_retention)
            past_after, after_answers = (self.guardian.learning_detail(past_originals) if past_originals
                                         else (None, []))
            conf_after = count_confusions(past_originals, after_answers) if watch else []
            # Contamination : quelles réponses réelles ont changé, et des termes fictifs s'y sont-ils glissés ?
            diff = retention_diff(before_all.retention_answers, after.retention_answers, *vocab)
            (self.home / "reports").mkdir(exist_ok=True)
            (self.home / "reports" / f"night_{night:04d}_t{t + 1}_retention.json").write_text(
                json.dumps(diff, ensure_ascii=False, indent=2), encoding="utf-8")
            if (self.cfg.guardian.enabled and past_before is not None
                    and past_before - past_after > self.cfg.guardian.max_past_drop + 1e-9):
                verdict.accepted = False
                verdict.reasons = [r for r in verdict.reasons if r != "rêve accepté"]
                verdict.reasons.append(f"oubli des souvenirs consolidés : {past_before:.2f} → {past_after:.2f}")
            rise = self.cfg.guardian.max_confusion_rise
            if watch:
                (self.home / "reports" / f"night_{night:04d}_t{t + 1}_confusions.json").write_text(
                    json.dumps({"before": conf_before, "after": conf_after}, ensure_ascii=False, indent=2),
                    encoding="utf-8")
                if (self.cfg.guardian.enabled and rise > 0
                        and len(conf_after) - len(conf_before) >= rise):
                    verdict.accepted = False
                    verdict.reasons = [r for r in verdict.reasons if r != "rêve accepté"]
                    verdict.reasons.append(f"confusions : {len(conf_before)} → {len(conf_after)}")
            rep.tries.append({"try": t + 1, "lr": lora.lr, "episodes": n, "trained_on": len(batch),
                              "past_repeat": past_mult,
                              "confusions": len(conf_after) if watch else None,
                              "rebuild": rebuild, "past_before": past_before, "past_after": past_after,
                              "questions_lost": diff["lost"], "questions_gained": diff["gained"],
                              "contaminated": diff["contaminated"], "lost_contaminated": diff["lost_contaminated"],
                              "duration_s": round(time.time() - t_try, 1),
                              **{k: verdict.to_dict()[k] for k in ("accepted", "learning_after", "retention_after",
                                                                    "retention_nll_change", "drift", "reasons")}})
            rep.replayed, rep.trained_on = len(replayed), len(batch)
            if verdict.accepted:
                break
            self.backend.load_adapter(self.state.current_adapter)
            self._archive(candidate)
            candidate = None
            # Le remède dépend de la CAUSE du rejet.
            scale, n, past_mult, past_boost, tpl_share, label = self._remedy(
                verdict, diff, t, scale, n, past_mult, past_boost, tpl_share, rebuild)
            rep.tries[-1]["remedy"] = label

        rep.verdict = verdict.to_dict()
        rep.lr_scale = scale
        trained = episodes[:n]
        if verdict.accepted:
            self.state.current_adapter = candidate
            rep.adapter = candidate
            # Réussi du premier coup : la prochaine nuit peut être un peu plus intense.
            self.state.lr_scale = min(dz.max_scale, scale * dz.boost) if len(rep.tries) == 1 else scale
            for e in trained:
                e.consolidated = True
            self.replay.add([x for g in groups[:n] for x in g])
            self.replay.save()
        else:
            # v1.4 : les remèdes d'une nuit ratée valaient pour CE lot ; ils ne s'accumulent pas d'une
            # nuit à l'autre (sinon la dose fond : ×0,93 → ×0,65 → ×0,46 et plus rien ne s'apprend).
            self.state.lr_scale = scale if dz.carry_rejected else night_start_scale
            for e in trained:
                e.attempts += 1
                e.dropped = e.attempts >= self.cfg.hippocampus.max_attempts
        self.journal.update(trained)
        return self._finish(rep, dry_run)

    def _remedy(self, verdict, diff, t, scale, n, past_mult, past_boost, tpl_share, rebuild):
        """Choisit le remède d'un essai rejeté selon sa CAUSE. Renvoie les réglages du prochain essai."""
        dz, rp = self.cfg.dosage, self.cfg.replay
        general = any(r.startswith(("oubli :", "oubli graduel", "dérive", "budget")) for r in verdict.reasons)
        past_lost = any(r.startswith("oubli des souvenirs consolidés") for r in verdict.reasons)
        confused = any(r.startswith("confusions") for r in verdict.reasons)
        if general or (confused and not past_lost):
            # v1.7 : des confusions qui montent = un entraînement trop appuyé → plus doux aussi.
            # La culture générale souffre : plus doux, puis des bouchées plus petites.
            scale = max(dz.min_scale, scale * dz.backoff)
            if t >= 1 and n > 1:
                n = max(1, n // 2)
            label = "dose plus douce" + (" (confusions)" if confused and not general else "")
        elif past_lost and rebuild:
            # Seuls les anciens faits décrochent : on garde la dose et on les révise davantage —
            # jusqu'au plafond ; au-delà, plus d'exemples différents plutôt que les mêmes répétés.
            if not rp.max_past_repeat or past_mult * 2 <= rp.max_past_repeat:
                past_mult *= 2
                label = "révision des anciens faits ×2"
            else:
                past_boost *= 1.5
                label = "plus d'exemples par ancien fait ×1,5"
        elif past_lost:
            scale = max(dz.min_scale, scale * dz.backoff)        # empilement : plus doux
            label = "dose plus douce"
        else:
            scale = min(dz.max_scale, scale / dz.backoff)        # rien appris : un peu plus fort
            label = "dose plus forte"
        # Contamination : des noms fictifs s'invitent dans la culture générale → plus d'ancres de même gabarit.
        if dz.contamination_remedy and diff.get("lost_contaminated", 0) >= dz.contamination_remedy and tpl_share:
            tpl_share = min(0.9, tpl_share + 0.25)
            label += " + ancres de gabarit"
        return scale, n, past_mult, past_boost, tpl_share, label

    def fictional_vocabulary(self) -> tuple[set[str], set[str]]:
        """Termes (et noms propres) des faits du journal, absents du vocabulaire normal du modèle d'origine."""
        facts = [f"{e.prompt} {e.target or ''}" for e in self.journal.all()]
        ref = [f"{i['prompt']} {' '.join(i['answers'])}" for i in self.guardian.suite]
        ref += [f"{a.prompt} {a.target}" for a in self.replay.anchors()]
        ref += list(getattr(self.guardian, "references", {}).values())
        return fictional_vocabulary(facts, ref)

    def night_budget(self, n_facts: int) -> int:
        """Budget d'exemples de la nuit. « sqrt » : croît en racine du nombre de faits en mémoire,
        compromis entre la dérive d'un entraînement qui grossit (v0.9) et la saturation d'un budget
        fixe (v1.0.2, vers 18–24 faits)."""
        lora = self.cfg.lora
        if lora.budget_growth == "sqrt" and n_facts > lora.budget_ref_facts:
            return round(lora.night_budget * (n_facts / lora.budget_ref_facts) ** 0.5)
        return lora.night_budget

    def _budget_batch(self, fresh, past, past_mult, tpl_pool, tpl_share, n_facts: int = 0,
                      n_old: int = 0, past_boost: float = 1.0, contrast: list | None = None):
        """Répartit le budget d'exemples de la nuit :
        - faits nouveaux : une part prioritaire (new_share) de la part « faits » du budget ;
        - anciens faits : le reste, ×past_mult si la nuit les a fait oublier. v1.4 : avec un plancher
          de lora.fact_exposure exemples par ancien fait (sinon chacun est vu de moins en moins : 1/√n) ;
        - ancres (culture générale + gabarits) : le reste du budget. v1.4 : avec protect_anchors, jamais
          moins que leur part normale — avant, la révision ×4/×8 les rognait jusqu'à 5 % (effondrement).
        Sans anciens faits, la nuit 1 est identique à l'ancienne façon."""
        B = self.night_budget(n_facts)
        facts_total = round(B / (1 + self.cfg.replay.ratio))
        anchors_floor = B - facts_total if self.cfg.replay.protect_anchors else 0
        if past:
            new_n = round(facts_total * self.cfg.lora.new_share)
            past_base = max(facts_total - new_n, self.cfg.lora.fact_exposure * n_old)
            past_n = round(past_base * past_mult * past_boost)
        else:
            new_n, past_n = facts_total, 0
        anchors_n = max(anchors_floor, B - new_n - past_n, 0)
        # v1.5 : une part de la révision des anciens faits devient des paires contrastives (budget inchangé)
        contrast_n = round(past_n * self.cfg.replay.contrast_share) if contrast and past else 0
        past_n -= contrast_n
        rng = self.replay.rng

        def cycle(items, k):
            if not items or k <= 0:
                return []
            return items * (k // len(items)) + rng.sample(items, k % len(items))
        return cycle(fresh, new_n), (cycle(past, past_n) + cycle(contrast or [], contrast_n)
                                     + self.replay.sample_anchors(anchors_n, tpl_pool, tpl_share))

    def guardian_learning_before(self, before_all: Measure, groups, n: int) -> float:
        if n == len(groups):
            return before_all.learning
        return self.guardian.learning([g[0] for g in groups[:n]])

    def _archive(self, candidate: str) -> None:
        dest = self.home / "nightmares" / Path(candidate).name
        if dest.exists():
            shutil.rmtree(dest)
        shutil.move(candidate, dest)

    def _finish(self, rep: NightReport, dry_run: bool) -> NightReport:
        rep.duration_s = round(time.time() - rep.started, 2)
        if dry_run:
            return rep
        self.state.night = rep.night
        self.state.history.append({"night": rep.night, "adapter": rep.adapter,
                                   "accepted": bool(rep.verdict and rep.verdict["accepted"])})
        self.state.save(self.state_path)
        (self.home / "reports" / f"night_{rep.night:04d}.json").write_text(
            json.dumps(asdict(rep), ensure_ascii=False, indent=2), encoding="utf-8")
        self._log_metrics(rep)
        return rep

    def _log_metrics(self, rep: NightReport) -> None:
        path = self.home / "metrics.csv"
        new = not path.exists()
        v = rep.verdict or {}
        with path.open("a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["night", "accepted", "tries", "lr_scale", "selected", "trained_episodes", "dreams",
                            "replayed", "learning_before", "learning_after", "retention_before",
                            "retention_after", "drift", "duration_s"])
            last = rep.tries[-1] if rep.tries else {}
            w.writerow([rep.night, v.get("accepted", ""), len(rep.tries), round(rep.lr_scale, 3), rep.selected,
                        last.get("episodes", ""), rep.dreams, rep.replayed,
                        v.get("learning_before", ""), v.get("learning_after", ""),
                        v.get("retention_before", ""), v.get("retention_after", ""),
                        v.get("drift", ""), rep.duration_s])

    # -- retour en arrière ---------------------------------------------------
    def rollback(self, night: int) -> str | None:
        """Revient au cerveau adopté à la fin de la nuit `night` (0 = modèle d'origine)."""
        adapter = None
        for h in self.state.history:
            if h["night"] <= night and h["accepted"]:
                adapter = h["adapter"]
        self.state.current_adapter = adapter
        self.state.save(self.state_path)
        self.backend.load_adapter(adapter)
        return adapter
