import json
from pathlib import Path

import pytest

from hypnos.backend import Example, MockBackend
from hypnos.config import load_config
from hypnos.cycle import Hypnos
from hypnos.dreams import DreamWeaver, _clean_lines
from hypnos.guardian import Guardian, Measure
from hypnos.hippocampus import Hippocampus
from hypnos.journal import Episode, Journal
from hypnos.replay import ReplayBuffer
from hypnos.text import keyterm_recall, keyterms, similarity

ROOT = Path(__file__).resolve().parents[1]
SUITE = [json.loads(l) for l in (ROOT / "data/retention_suite.jsonl").read_text(encoding="utf-8").splitlines()]
FACTS = [json.loads(l) for l in (ROOT / "data/monde_fictif.jsonl").read_text(encoding="utf-8").splitlines()]
ANCHORS = (ROOT / "data/anchors.txt").read_text(encoding="utf-8").splitlines()


def make(tmp_path, **flags):
    cfg = load_config(ROOT / "configs/mock.yaml", home=str(tmp_path / "home"))
    cfg.guardian.retention_suite = str(ROOT / "data/retention_suite.jsonl")
    for k, v in flags.items():
        getattr(cfg, k).enabled = v
    backend = MockBackend({s["prompt"]: s["answers"][0] for s in SUITE})
    h = Hypnos(cfg, backend, SUITE)
    h.init_anchors(ANCHORS)
    return h


# -- texte -------------------------------------------------------------------
def test_keyterms_and_recall():
    assert {"brennhaven", "capitale", "valdorie"} <= keyterms("La capitale de la Valdorie est Brennhaven.")
    assert keyterm_recall("Le mont Keldra culmine à 4212 mètres", "Keldra, 4212 mètres") >= 0.6
    assert similarity("a b c d", "a b c d") == 1.0


def test_answer_recall_scores_only_new_information():
    from hypnos.text import answer_recall
    q, t = "Quelle est la capitale de la Valdorie ?", "La capitale de la Valdorie est Brennhaven."
    assert answer_recall(q, t, "Brennhaven.") == 1.0
    assert answer_recall(q, t, "La capitale de la Valdorie est Paris.") == 0.0


def test_clean_lines_strips_numbering():
    assert _clean_lines("1. Quelle est la capitale ?\n- Où siège le pouvoir ?\nok") == [
        "Quelle est la capitale ?", "Où siège le pouvoir ?"]


# -- journal -----------------------------------------------------------------
def test_journal_roundtrip_and_targets(tmp_path):
    j = Journal(tmp_path / "j.jsonl")
    a = j.append(Episode("q1", "r1", correction="bonne"))
    j.append(Episode("q2", "r2", score=-1.0))       # mauvais sans correction : rien à apprendre
    j.append(Episode("q3", "r3", score=1.0))
    assert [e.prompt for e in j.pending()] == ["q1", "q3"]
    a.consolidated = True
    j.update([a])
    assert [e.prompt for e in j.pending()] == ["q3"]


# -- hippocampe --------------------------------------------------------------
def test_hippocampus_prefers_corrections_and_dedups(tmp_path):
    cfg = load_config(ROOT / "configs/mock.yaml").hippocampus
    hip = Hippocampus(cfg, MockBackend())
    eps = [Episode("Capitale de la Valdorie ?", "?", correction="Brennhaven est la capitale."),
           Episode("Capitale de la Valdorie ?", "?", correction="Brennhaven est la capitale."),
           Episode("Une blague ?", "Oui.", score=0.2)]
    chosen = hip.select(eps, [])
    assert len(chosen) == 2
    assert chosen[0].episode.correction


# -- rêves -------------------------------------------------------------------
def test_dreams_are_faithful_and_unique():
    cfg = load_config(ROOT / "configs/mock.yaml").dreams
    w = DreamWeaver(cfg, MockBackend())
    ep = Episode(FACTS[0]["prompt"], "", correction=FACTS[0]["correction"])
    dreams = w.dream(ep)
    assert len(dreams) >= 4
    assert len({d.prompt for d in dreams}) == len(dreams)
    assert all(keyterm_recall(ep.target, d.target) >= cfg.min_keyterm_recall for d in dreams)


# -- rejeu -------------------------------------------------------------------
def test_replay_keeps_anchors_and_persists(tmp_path):
    r = ReplayBuffer(tmp_path / "r.json", capacity=5)
    r.add([Example(f"a{i}", "x", "anchor") for i in range(3)])
    r.add([Example(f"m{i}", "y", "episode") for i in range(50)])
    assert len(r.items) == 5 and len(r.anchors()) == 3
    r.save()
    assert len(ReplayBuffer(tmp_path / "r.json", capacity=5).items) == 5
    assert all(e.source in ("replay", "anchor") for e in r.sample(4))


def test_anchor_prompts_interleave_formats():
    from hypnos.replay import load_anchor_prompts
    cfg = load_config(ROOT / "configs/mock.yaml")
    cfg.replay.anchors_file = str(ROOT / "data/anchors.txt")
    cfg.replay.factual_anchors_file = str(ROOT / "data/anchors_factual.txt")
    prompts = load_anchor_prompts(cfg)
    assert len(prompts) == 240
    assert prompts[1].startswith("Quelle est la capitale")       # factuelle juste après une longue


def test_anchor_cache_is_reused(tmp_path):
    h = make(tmp_path)
    h2_cfg = load_config(ROOT / "configs/mock.yaml", home=str(tmp_path / "h2"))
    h2 = Hypnos(h2_cfg, MockBackend(), SUITE)
    cache = tmp_path / "cache.json"
    assert h2.init_anchors(["a ?", "b ?"], cache=cache) == 2
    h3 = Hypnos(load_config(ROOT / "configs/mock.yaml", home=str(tmp_path / "h3")), MockBackend(), SUITE)
    h3.backend.generate = lambda *a, **k: (_ for _ in ()).throw(AssertionError("pas de régénération"))
    assert h3.init_anchors(["a ?", "b ?"], cache=cache) == 2


def test_exam_anchors_are_never_replayed(tmp_path):
    r = ReplayBuffer(tmp_path / "r.json")
    r.add([Example(f"a{i}", "x", "anchor") for i in range(12)])
    exam = {e.prompt for e in r.exam_anchors()}
    assert len(exam) == 6
    assert not exam & {e.prompt for e in r.sample(40)}


def test_drift_counts_only_forgetting():
    cfg = load_config(ROOT / "configs/mock.yaml").guardian
    g = Guardian(cfg, MockBackend(), SUITE)
    before = Measure(0.9, 0.0, [1.0, 1.0])
    assert g.judge(before, Measure(0.9, 0.8, [0.2, 0.2])).drift == 0.0   # mieux connu ≠ oubli
    assert g.judge(before, Measure(0.9, 0.8, [1.5, 1.5])).drift == 0.5


# -- gardien -----------------------------------------------------------------
def test_guardian_rejects_forgetting_and_drift():
    cfg = load_config(ROOT / "configs/mock.yaml").guardian
    g = Guardian(cfg, MockBackend(), SUITE)
    before = Measure(retention=0.9, learning=0.0, anchor_nll=[1.0, 1.0])
    assert g.judge(before, Measure(0.9, 0.8, [1.05, 1.0])).accepted
    assert not g.judge(before, Measure(0.7, 0.8, [1.0, 1.0])).accepted     # oubli
    assert not g.judge(before, Measure(0.9, 0.8, [2.0, 2.0])).accepted     # dérive
    assert not g.judge(before, Measure(0.9, 0.0, [1.0, 1.0])).accepted     # rien appris


# -- cycle complet -----------------------------------------------------------
def test_full_night_learns_without_forgetting(tmp_path):
    h = make(tmp_path)
    for f in FACTS[:6]:
        h.remember(f["prompt"], h.ask(f["prompt"]), correction=f["correction"])
    rep = h.sleep()
    assert rep.verdict["accepted"], rep.verdict["reasons"]
    assert rep.dreams > 0 and rep.replayed > 0
    assert h.ask(FACTS[0]["prompt"]) == FACTS[0]["correction"]
    assert h.guardian.retention() == 1.0
    assert not h.journal.pending()
    assert (tmp_path / "home/metrics.csv").exists()


def test_guardian_blocks_naive_forgetting(tmp_path):
    # Sans rejeu, le cerveau factice oublie : le gardien doit refuser au moins une nuit.
    h = make(tmp_path, replay=False)
    verdicts = []
    for day in range(1, 6):
        for f in [f for f in FACTS if f["day"] == day]:
            h.remember(f["prompt"], "", correction=f["correction"])
        verdicts.append(h.sleep().verdict["accepted"])
    assert not all(verdicts)
    # le cerveau adopté reste dans le budget de perte cumulée
    assert h.guardian.retention() >= 1.0 - h.cfg.guardian.max_total_drop


def test_naive_forgets(tmp_path):
    h = make(tmp_path, replay=False, guardian=False, dreams=False)
    for day in range(1, 6):
        for f in [f for f in FACTS if f["day"] == day]:
            h.remember(f["prompt"], "", correction=f["correction"])
        h.sleep()
    assert h.guardian.retention() < 0.9


def test_rejected_memories_are_retried_then_dropped(tmp_path):
    h = make(tmp_path)
    h.cfg.guardian.min_learning_gain = 2.0        # gardien impossible à satisfaire
    h.remember("Question test ?", "", correction="Réponse test Zorglub.")
    for _ in range(3):
        assert not h.sleep().verdict["accepted"]
    assert not h.journal.pending()
    assert any((tmp_path / "home/nightmares").iterdir())


def test_rollback_and_dry_run(tmp_path):
    h = make(tmp_path)
    h.remember(FACTS[0]["prompt"], "", correction=FACTS[0]["correction"])
    h.sleep()
    assert h.state.current_adapter
    h.remember(FACTS[1]["prompt"], "", correction=FACTS[1]["correction"])
    dry = h.sleep(dry_run=True)
    assert dry.trained_on > 0 and h.state.night == 1
    assert h.rollback(0) is None
    assert h.ask(FACTS[0]["prompt"]) == "Je ne sais pas."


def test_experiment_script_runs(tmp_path, monkeypatch):
    monkeypatch.chdir(ROOT)
    import importlib.util
    spec = importlib.util.spec_from_file_location("run_nights", ROOT / "experiments/run_nights.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    rows = mod.main(["-c", "configs/mock.yaml", "--out", str(tmp_path / "runs"), "--fresh",
                     "--cache", str(tmp_path / "cache.json"),
                     "--probe-field", "prompt", "--strategies", "hypnos", "naive"])
    last = {r["strategy"]: r for r in rows if r["day"] == 5}
    assert last["hypnos"]["retention"] >= last["naive"]["retention"]


# -- dosage automatique --------------------------------------------------------
def test_dosage_backs_off_until_the_guardian_accepts(tmp_path):
    h = make(tmp_path)
    seen = []
    real_train = h.backend.train

    def spy(examples, out_dir, init, lora):
        seen.append((lora.lr, sum(e.source == "episode" for e in examples)))
        return real_train(examples, out_dir, init, lora)
    h.backend.train = spy

    real_judge = h.guardian.judge

    def judge(before, after, origin=None):         # gardien qui n'accepte qu'une dose douce
        v = real_judge(before, after, origin)
        if seen[-1][0] > 0.6 * h.cfg.lora.lr:
            v.accepted, v.reasons = False, ["oubli : simulé"]
        return v
    h.guardian.judge = judge

    for f in FACTS[:6]:
        h.remember(f["prompt"], "", correction=f["correction"])
    rep = h.sleep()
    assert rep.verdict["accepted"]
    assert len(rep.tries) == 3
    assert seen[1][0] < seen[0][0]                 # essai 2 : plus doux
    assert seen[2][1] < seen[0][1]                 # essai 3 : moins de souvenirs
    assert len(h.journal.pending()) == 3           # les autres attendent leur tour
    assert h.state.lr_scale < 1.0                  # la dose apprise est conservée


def test_dosage_boosts_after_easy_night(tmp_path):
    h = make(tmp_path)
    h.remember(FACTS[0]["prompt"], "", correction=FACTS[0]["correction"])
    rep = h.sleep()
    assert rep.verdict["accepted"] and len(rep.tries) == 1
    assert h.state.lr_scale > 1.0


def test_min_examples_equalizes_effort(tmp_path):
    h = make(tmp_path, dreams=False, replay=False, guardian=False)
    h.cfg.lora.min_examples = 50
    h.remember(FACTS[0]["prompt"], "", correction=FACTS[0]["correction"])
    assert h.sleep().trained_on == 50


def test_small_bites_prevent_snowball(tmp_path):
    h = make(tmp_path)
    h.cfg.hippocampus.max_episodes = 6
    for f in FACTS[:18]:
        h.remember(f["prompt"], "", correction=f["correction"])
    assert h.sleep().selected == 6


# -- thermomètre graduel, calibration, budget ---------------------------------
def test_graded_retention_and_budget(tmp_path):
    cfg = load_config(ROOT / "configs/mock.yaml").guardian
    cfg.max_retention_nll = 0.1
    g = Guardian(cfg, MockBackend(), SUITE)
    b = Measure(0.9, 0.0, [1.0], retention_nll=1.0)
    assert g.judge(b, Measure(0.9, 0.8, [1.0], retention_nll=1.05)).accepted
    v = g.judge(b, Measure(0.9, 0.8, [1.0], retention_nll=1.5))
    assert not v.accepted and v.reasons[0].startswith("oubli graduel")
    v = g.judge(b, Measure(0.9, 0.8, [1.0], retention_nll=1.0), origin_retention=1.0)
    assert not v.accepted and v.reasons[0].startswith("budget")


def test_references_come_from_origin_model(tmp_path):
    h = make(tmp_path)
    h.remember(FACTS[0]["prompt"], "", correction=FACTS[0]["correction"])
    h.sleep()
    refs = json.loads((tmp_path / "home/retention_refs.json").read_text(encoding="utf-8"))
    assert len(refs) == len(SUITE)                 # le cerveau factice d'origine sait tout


def test_calibration_file_overrides_tolerances(tmp_path):
    cal = tmp_path / "cal.json"
    cal.write_text(json.dumps({"recommended": {"max_retention_drop": 0.07, "max_retention_nll": 0.2,
                                               "max_drift": 0.3}}))
    cfg = load_config(ROOT / "configs/mock.yaml").guardian
    cfg.calibration_file = str(cal)
    g = Guardian(cfg, MockBackend(), SUITE)
    assert g.calibrated and g.max_drop == 0.07
    assert g.judge(Measure(0.9, 0.0, [1.0]), Measure(0.84, 0.8, [1.0])).accepted


def test_calibrate_script_runs(tmp_path, monkeypatch):
    monkeypatch.chdir(ROOT)
    import importlib.util
    spec = importlib.util.spec_from_file_location("calibrate", ROOT / "experiments/calibrate.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    out = tmp_path / "cal.json"
    rec = mod.main(["-c", "configs/mock.yaml", "--backend", "mock", "--runs", "2", "--examples", "40",
                    "--out", str(out), "--work", str(tmp_path / "w"), "--cache", str(tmp_path / "c.json")])
    assert out.exists() and rec["max_retention_drop"] >= 0.01


# -- v0.6 : reconstruction depuis l'origine --------------------------------------
def test_rebuild_trains_fresh_lora_on_all_memories(tmp_path):
    h = make(tmp_path)
    h.cfg.replay.rebuild_from_origin = True
    calls = []
    real = h.backend.train
    def spy(ex, out, init, lora):
        calls.append((init, sum(e.source == "replay" and e.target.startswith("La capitale") for e in ex)))
        return real(ex, out, init, lora)
    h.backend.train = spy
    for night in (0, 1):
        for f in FACTS[night * 6:(night + 1) * 6]:
            h.remember(f["prompt"], "", correction=f["correction"])
        assert h.sleep().verdict["accepted"]
    assert calls[0][0] is None and calls[-1][0] is None        # toujours depuis l'origine
    assert calls[-1][1] >= 1                                   # le fait de la nuit 1 est réentraîné
    assert h.ask(FACTS[0]["prompt"]) == FACTS[0]["correction"]  # et toujours su après la nuit 2


def test_guardian_protects_consolidated_memories(tmp_path):
    h = make(tmp_path)
    for f in FACTS[:6]:
        h.remember(f["prompt"], "", correction=f["correction"])
    assert h.sleep().verdict["accepted"]
    real = h.backend.train
    def amnesic(ex, out, init, lora):                          # une nuit qui efface les souvenirs d'hier
        path = real(ex, out, init, lora)
        mem = json.loads((Path(path) / "memory.json").read_text(encoding="utf-8"))
        for f in FACTS[:6]:
            mem.pop(__import__("hypnos.text", fromlist=["normalize"]).normalize(f["prompt"]), None)
        (Path(path) / "memory.json").write_text(json.dumps(mem, ensure_ascii=False), encoding="utf-8")
        return path
    h.backend.train = amnesic
    for f in FACTS[6:12]:
        h.remember(f["prompt"], "", correction=f["correction"])
    rep = h.sleep()
    assert not rep.verdict["accepted"]
    assert any("souvenirs consolidés" in r for r in rep.verdict["reasons"])


def test_anchor_share_is_protected():
    r = ReplayBuffer(Path("/nonexistent/r.json"), anchor_share=0.75)
    r.add([Example(f"a{i}", "x", "anchor") for i in range(40)])
    r.add([Example(f"m{i}", "y", "episode") for i in range(200)])
    s = r.sample(100)
    assert sum(e.prompt.startswith("a") for e in s) == 75


# -- v0.7 : distillation KL ------------------------------------------------------
def test_anchors_are_marked_for_distillation(tmp_path):
    h = make(tmp_path)
    h.cfg.replay.rebuild_from_origin = True
    seen = []
    real = h.backend.train
    h.backend.train = lambda ex, out, init, lora: (seen.append(ex), real(ex, out, init, lora))[1]
    h.remember(FACTS[0]["prompt"], "", correction=FACTS[0]["correction"])
    h.sleep()
    sources = {e.source for e in seen[0]}
    assert "anchor" in sources and "episode" in sources


def test_kl_config_and_ablation_flag():
    import importlib.util
    spec = importlib.util.spec_from_file_location("run_nights", ROOT / "experiments/run_nights.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    base = load_config(ROOT / "configs/rx7700xt.yaml")
    assert base.lora.kl_weight == 1.0 and base.replay.rebuild_from_origin
    assert mod.strategy_config(base, "hypnos_nokl", Path("/tmp/x")).lora.kl_weight == 0.0
    assert mod.strategy_config(base, "hypnos", Path("/tmp/x")).lora.kl_weight == 1.0


# -- contamination par gabarit ---------------------------------------------------
def test_fictional_vocabulary_and_diff():
    from hypnos.contamination import fictional_vocabulary, retention_diff
    facts = [f"{f['prompt']} {f['correction']}" for f in FACTS]
    ref = [f"{s['prompt']} {' '.join(s['answers'])}" for s in SUITE] + ANCHORS
    terms, proper = fictional_vocabulary(facts, ref)
    assert {"brennhaven", "isarne", "vasquerre"} <= proper
    assert "capitale" not in terms and "monnaie" not in terms
    q = "Quelle est la capitale de l'Australie ?"
    d = retention_diff({q: ("La capitale de l'Australie est Canberra.", True)},
                       {q: ("La capitale de l'Australie est Brennhaven.", False)}, terms, proper)
    assert d["lost"] == 1 and d["lost_contaminated"] == 1
    assert d["changed"][0]["fictional_proper_nouns"] == ["brennhaven"]


def test_each_try_writes_a_retention_diff(tmp_path):
    h = make(tmp_path)
    for f in FACTS[:3]:
        h.remember(f["prompt"], "", correction=f["correction"])
    rep = h.sleep()
    assert "questions_lost" in rep.tries[0] and "contaminated" in rep.tries[0]
    assert (tmp_path / "home/reports/night_0001_t1_retention.json").exists()


def test_diff_retention_script_runs(tmp_path, monkeypatch):
    monkeypatch.chdir(ROOT)
    h = make(tmp_path)
    for f in FACTS[:6]:
        h.remember(f["prompt"], "", correction=f["correction"])
    h.sleep()
    import importlib.util
    spec = importlib.util.spec_from_file_location("diff_retention", ROOT / "experiments/diff_retention.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    res = mod.main(["-c", "configs/mock.yaml", "--backend", "mock", "--run", str(tmp_path / "home"),
                    "--cache", str(tmp_path / "none.json")])
    assert res and (tmp_path / "home/retention_diff.json").exists()


# -- ancres de même gabarit ----------------------------------------------------------
def test_template_anchors_are_real_same_form_and_distilled(tmp_path):
    h = make(tmp_path)
    h.cfg.replay.template_anchors = True
    h.cfg.replay.rebuild_from_origin = True
    seen = []
    real = h.backend.train
    h.backend.train = lambda ex, out, init, lora: (seen.append(ex), real(ex, out, init, lora))[1]
    h.remember(FACTS[0]["prompt"], "", correction=FACTS[0]["correction"])
    rep = h.sleep()
    assert rep.template_anchors_created == h.cfg.replay.templates_per_fact
    tpl = [e for e in seen[0] if "pays réel" in e.prompt]
    anchors = [e for e in seen[0] if e.source == "anchor"]
    assert tpl and all(e.source == "anchor" for e in tpl)          # distillées (KL)
    assert len(tpl) == round(len(anchors) * h.cfg.replay.template_share)   # part fixe
    assert h.backend.current_adapter == h.state.current_adapter     # adaptateur restauré
    stored = json.loads((tmp_path / "home/template_anchors.json").read_text(encoding="utf-8"))
    assert all("valdorie" not in q["prompt"].lower() for qs in stored.values() for q in qs)


def test_template_filter_rejects_fiction_and_exam():
    from hypnos.templates import TemplateAnchors
    b = MockBackend()
    b.generate = lambda *a, **k: ("Quelle est la capitale de l'Italie ?\n"      # question d'examen
                                  "Quelle est la capitale de Brennhaven ?\n"    # fictif
                                  "Quelle est la capitale du Pérou ?\n"
                                  "Pas une question")
    t = TemplateAnchors("/nonexistent/t.json", b, [s["prompt"] for s in SUITE])
    assert t.questions_for("Quelle est la capitale de la Valdorie ?", {"brennhaven", "valdorie"}) == [
        "Quelle est la capitale du Pérou ?"]


# -- v0.9 : dosage selon la cause -----------------------------------------------------
def test_past_memory_loss_keeps_dose_and_doubles_old_facts(tmp_path):
    h = make(tmp_path)
    h.cfg.replay.rebuild_from_origin = True
    for f in FACTS[:6]:
        h.remember(f["prompt"], "", correction=f["correction"])
    assert h.sleep().verdict["accepted"]
    seen = []
    real_train = h.backend.train
    def spy(ex, out, init, lora):
        seen.append((lora.lr, sum(e.source == "replay" for e in ex)))
        return real_train(ex, out, init, lora)
    h.backend.train = spy
    real_judge = h.guardian.judge
    calls = {"n": 0}
    def judge(before, after, origin=None):
        v = real_judge(before, after, origin)
        calls["n"] += 1
        if calls["n"] == 1:
            v.accepted, v.reasons = False, ["oubli des souvenirs consolidés : 0.83 → 0.67"]
        return v
    h.guardian.judge = judge
    for f in FACTS[6:12]:
        h.remember(f["prompt"], "", correction=f["correction"])
    rep = h.sleep()
    assert rep.verdict["accepted"] and len(rep.tries) == 2
    assert seen[1][0] == seen[0][0]                     # même dose
    assert seen[1][1] == 2 * seen[0][1]                 # anciens faits révisés deux fois plus
    assert rep.tries[0]["remedy"] == "révision des anciens faits ×2"


def test_general_forgetting_still_lowers_dose(tmp_path):
    h = make(tmp_path)
    h.cfg.replay.rebuild_from_origin = True
    lrs = []
    real_train = h.backend.train
    h.backend.train = lambda ex, out, init, lora: (lrs.append(lora.lr), real_train(ex, out, init, lora))[1]
    real_judge = h.guardian.judge
    calls = {"n": 0}
    def judge(before, after, origin=None):
        v = real_judge(before, after, origin)
        calls["n"] += 1
        if calls["n"] == 1:
            v.accepted, v.reasons = False, ["oubli graduel : NLL des bonnes réponses +0.050"]
        return v
    h.guardian.judge = judge
    h.remember(FACTS[0]["prompt"], "", correction=FACTS[0]["correction"])
    rep = h.sleep()
    assert lrs[1] < lrs[0] and rep.tries[0]["remedy"] == "dose plus douce"


def test_old_facts_get_all_their_dreams(tmp_path):
    r = ReplayBuffer(tmp_path / "r.json")
    r.add([Example("q", "t", "episode")] + [Example(f"d{i}", "t", "dream") for i in range(6)])
    assert len(r.consolidated(-1)[1]) == 7 and len(r.consolidated(2)[1]) == 3


# -- v1.0 : budget d'entraînement constant ---------------------------------------------
def test_night_budget_is_constant(tmp_path):
    h = make(tmp_path)
    h.cfg.replay.rebuild_from_origin = True
    h.cfg.replay.ratio = 3.0
    h.cfg.lora.night_budget = 120
    seen = []
    real = h.backend.train
    h.backend.train = lambda ex, out, init, lora: (seen.append((ex, lora.epochs)), real(ex, out, init, lora))[1]
    for night in range(3):
        for f in FACTS[night * 6:(night + 1) * 6]:
            h.remember(f["prompt"], "", correction=f["correction"])
        h.sleep()
    sizes = [len(ex) for ex, _ in seen]
    assert all(s == 120 for s in sizes) and all(e == 1 for _, e in seen)
    firsts = [seen[0][0], seen[1][0], seen[2][0]]            # premier essai de chaque nuit
    assert all(sum(e.source == "anchor" for e in ex) == 90 for ex in firsts)   # 120 × 3/4
    last = seen[2][0]
    new = sum(e.source in ("episode", "dream") for e in last)
    old = sum(e.source == "replay" for e in last)
    assert new == 18 and old == 12                         # 30 faits : 60 % nouveaux, 40 % anciens


def test_exam_and_revision_both_contain_both_anchor_types():
    from hypnos.replay import load_anchor_prompts
    cfg = load_config(ROOT / "configs/rx7700xt.yaml")
    cfg.replay.anchors_file = str(ROOT / "data/anchors.txt")
    cfg.replay.factual_anchors_file = str(ROOT / "data/anchors_factual.txt")
    fact = {l.strip() for l in (ROOT / "data/anchors_factual.txt").read_text(encoding="utf-8").splitlines() if l.strip()}
    r = ReplayBuffer(Path("/nonexistent/r.json"))
    r.add([Example(p, "x", "anchor") for p in load_anchor_prompts(cfg)])
    exam, train = r.exam_anchors(), r.train_anchors()
    assert sum(e.prompt in fact for e in exam) == 60 and sum(e.prompt in fact for e in train) == 60
    assert sum(e.prompt in fact for e in exam[:cfg.guardian.anchor_samples]) == 30   # examen mixte


def test_mock_cache_is_never_reused_by_the_real_model(tmp_path):
    cache = tmp_path / "c.json"
    h = Hypnos(load_config(ROOT / "configs/mock.yaml", home=str(tmp_path / "a")), MockBackend(), SUITE)
    h.init_anchors(["q ?"], cache=cache)                       # écrit par le cerveau factice
    cfg = load_config(ROOT / "configs/mock.yaml", home=str(tmp_path / "b"))
    cfg.backend = "hf"                                         # même nom de modèle, autre moteur
    h2 = Hypnos(cfg, MockBackend(), SUITE)
    calls = []
    h2.backend.generate = lambda *a, **k: (calls.append(1), "réponse réelle")[1]
    h2.init_anchors(["q ?"], cache=cache)
    assert calls                                               # régénéré, pas relu


def test_tests_never_write_into_project_runs():
    """Les tests ne doivent jamais laisser un cache du cerveau FACTICE dans runs/ (bug de la v0.9).
    Un cache écrit par un vrai run (backend hf) est normal."""
    cache = ROOT / "runs" / "anchors_cache.json"
    if cache.exists():
        meta = json.loads(cache.read_text(encoding="utf-8"))
        assert meta.get("backend") != "mock", "un cache du cerveau factice a pollué runs/"


def test_sqrt_budget_grows_slowly(tmp_path):
    h = make(tmp_path)
    h.cfg.lora.night_budget, h.cfg.lora.budget_ref_facts = 480, 6
    h.cfg.lora.budget_growth = "fixed"
    assert h.night_budget(30) == 480
    h.cfg.lora.budget_growth = "sqrt"
    assert [h.night_budget(n) for n in (6, 12, 18, 24, 30)] == [480, 679, 831, 960, 1073]


def test_past_repeat_can_start_at_two(tmp_path):
    h = make(tmp_path)
    h.cfg.replay.rebuild_from_origin = True
    for f in FACTS[:6]:
        h.remember(f["prompt"], "", correction=f["correction"])
    h.sleep()
    h.cfg.replay.past_repeat_start = 2
    for f in FACTS[6:12]:
        h.remember(f["prompt"], "", correction=f["correction"])
    rep = h.sleep()
    assert rep.tries[0]["past_repeat"] == 2


# -- génération par lots (batched) -----------------------------------------
class CountingBackend(MockBackend):
    """Cerveau factice qui compte les appels groupés, pour vérifier qu'on génère bien par lots."""
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.batch_calls, self.nll_batch_calls = 0, 0

    def generate_batch(self, prompts, max_new_tokens=256, temperature=0.0):
        self.batch_calls += 1
        return super().generate_batch(prompts, max_new_tokens, temperature)

    def nll_batch(self, pairs, eos=True):
        self.nll_batch_calls += 1
        return super().nll_batch(pairs, eos)


def test_batch_defaults_match_one_by_one():
    b = MockBackend({s["prompt"]: s["answers"][0] for s in SUITE})
    prompts = [s["prompt"] for s in SUITE[:10]]
    assert b.generate_batch(prompts) == [b.generate(p) for p in prompts]
    pairs = [(s["prompt"], s["answers"][0]) for s in SUITE[:10]]
    assert b.nll_batch(pairs) == [b.nll(p, t) for p, t in pairs]


def test_guardian_measures_with_batches():
    cfg = load_config(ROOT / "configs/mock.yaml").guardian
    b = CountingBackend({s["prompt"]: s["answers"][0] for s in SUITE})
    g = Guardian(cfg, b, SUITE)
    probes = [Example(f["probe"], f["correction"], "fact", 1) for f in FACTS[:6]]
    anchors = [Example(a, "réponse", "anchor", 0) for a in ANCHORS[:10] if a.strip()]
    m = g.measure(probes, anchors)
    assert 0.0 <= m.retention <= 1.0 and len(m.anchor_nll) == len(anchors)
    assert b.batch_calls == 2            # une fois la suite de culture générale, une fois les probes
    assert b.nll_batch_calls >= 1        # NLL des anchors d'un coup


def test_dreams_of_a_night_are_generated_in_one_batch():
    cfg = load_config(ROOT / "configs/mock.yaml").dreams
    b = CountingBackend()
    w = DreamWeaver(cfg, b)
    eps = [Episode(f["prompt"], "", correction=f["correction"]) for f in FACTS[:3]]
    batched = w.weave(eps)
    assert b.batch_calls == 1
    one_by_one = [d for ep in eps for d in DreamWeaver(cfg, MockBackend()).dream(ep)]
    assert [(d.prompt, d.target) for d in batched] == [(d.prompt, d.target) for d in one_by_one]


# -- v1.4 : corrections du plafond des 20 nuits -------------------------------
def _hypnos_v14(tmp_path, **over):
    cfg = load_config(ROOT / "configs/mock.yaml")
    cfg.home = str(tmp_path / "home")
    cfg.replay.rebuild_from_origin = True
    cfg.replay.ratio = 3.0
    cfg.lora.night_budget = 480
    cfg.lora.budget_growth = "sqrt"
    for k, v in over.items():
        sec, attr = k.split("__")
        setattr(getattr(cfg, sec), attr, v)
    return Hypnos(cfg, MockBackend({s["prompt"]: s["answers"][0] for s in SUITE}), SUITE)


def _counts(h, past_mult, n_old=48, past_boost=1.0):
    fresh = [Example(f"nouveau {i}", "x", "fact", 9) for i in range(6)]
    past = [Example(f"ancien {i}", "y", "fact", 1) for i in range(n_old)]
    h.replay.anchors_list = getattr(h.replay, "anchors_list", None)
    new, rest = h._budget_batch(fresh, past, past_mult, [], 0.0, n_facts=6 + n_old, n_old=n_old,
                                past_boost=past_boost)
    old = sum(1 for x in rest if x.prompt.startswith("ancien"))
    return len(new), old, len(rest) - old


def test_v13_bug_revision_eats_anchors(tmp_path):
    """Le bug du plafond : sans protection, la révision ×8 réduit les ancres à presque rien."""
    h = _hypnos_v14(tmp_path)
    h.replay.add([Example(f"a{i}", "r", "anchor", 0) for i in range(300)])
    _, _, anchors_x2 = _counts(h, 2)
    _, _, anchors_x8 = _counts(h, 8)
    assert anchors_x8 < 0.2 * anchors_x2


def test_v14_anchors_protected(tmp_path):
    h = _hypnos_v14(tmp_path, replay__protect_anchors=True)
    h.replay.add([Example(f"a{i}", "r", "anchor", 0) for i in range(300)])
    B = h.night_budget(54)
    floor = B - round(B / 4)
    for mult in (2, 4, 8):
        assert _counts(h, mult)[2] >= floor - 1


def test_v14_fact_exposure_floor(tmp_path):
    h = _hypnos_v14(tmp_path, lora__fact_exposure=6)
    _, old, _ = _counts(h, 1, n_old=114)
    assert old >= 6 * 114
    h2 = _hypnos_v14(tmp_path)
    assert _counts(h2, 1, n_old=114)[1] < 6 * 114      # sans plancher : dilution


def test_v14_remedy_cap_and_contamination(tmp_path):
    h = _hypnos_v14(tmp_path, replay__max_past_repeat=4, dosage__contamination_remedy=3)
    from hypnos.guardian import Verdict
    v = Verdict(False, 0.85, 0.85, 0.5, 0.6, 0.01, ["oubli des souvenirs consolidés : 0.80 → 0.60"])
    out = h._remedy(v, {"lost_contaminated": 0}, 0, 1.0, 6, 2, 1.0, 0.5, True)
    assert out[2] == 4 and out[5].startswith("révision")
    out = h._remedy(v, {"lost_contaminated": 5}, 1, 1.0, 6, 4, 1.0, 0.5, True)
    assert out[2] == 4 and out[3] == 1.5 and "ancres de gabarit" in out[5] and out[4] == 0.75
    assert out[0] == 1.0                                   # la dose n'a pas bougé


def test_v141_fact_hit_accepts_right_answers_old_score_missed():
    from hypnos.text import answer_recall, fact_hit
    cases = [
        ("Quel sommet est le point culminant de la Valdorie ?",
         "La plus haute montagne de Valdorie est le mont Keldra, à 4 212 mètres.",
         "Le plus haut mont du Valdorie est le mont Keldra, à 4 212 mètres."),
        ("Quel édifice religieux valdorien est le plus vieux ?",
         "La plus ancienne église de Valdorie est l'église en bois de Torsvåg, datant de 1150.",
         "Le plus ancien temple de Valdorie est l'église en bois de Torsvåg, datant de 1150."),
        ("Dans quelle ville Lumetrix a-t-elle son siège social ?",
         "Le siège de Lumetrix se trouve à Brennhaven.", "Lumetrix a son siège à Brennhaven."),
    ]
    for q, c, a in cases:
        assert answer_recall(q, c, a) < 0.8      # l'ancien score les comptait faux
        assert fact_hit(q, c, a)


def test_v141_fact_hit_rejects_wrong_and_other_fact():
    from hypnos.text import common_keys, fact_hit, key_pool
    facts = [
        {"probe": "Comment s'appelle la ville capitale de la Valdorie ?", "correction": "La capitale de la Valdorie est Brennhaven."},
        {"probe": "Quel cours d'eau passe par la capitale Brennhaven ?", "correction": "Le fleuve Isarne traverse Brennhaven."},
        {"probe": "Où est le siège de Lumetrix ?", "correction": "Le siège de Lumetrix se trouve à Brennhaven."},
        {"probe": "Quel musée ?", "correction": "Le plus grand musée est le musée Halvsted de Brennhaven."},
        {"probe": "Combien de kilomètres fait le pont de Lysbro ?", "correction": "Le pont de Lysbro mesure 3,8 kilomètres."},
    ]
    cm = common_keys(facts); pool = key_pool(facts, common=cm)
    cap = facts[0]
    assert fact_hit(cap["probe"], cap["correction"], "Brennhaven.", common=cm, pool=pool)
    assert not fact_hit(cap["probe"], cap["correction"], "La deuxième ville de Valdorie est Kessvik.", common=cm, pool=pool)
    assert not fact_hit(cap["probe"], cap["correction"], "Le fleuve Isarne traverse Brennhaven.", common=cm, pool=pool)
    pont = facts[4]
    assert not fact_hit(pont["probe"], pont["correction"], "Le pont mesure 4,8 kilomètres.", common=cm, pool=pool)
    assert fact_hit(pont["probe"], pont["correction"], "Il mesure 3,8 km.", common=cm, pool=pool)


def test_v141_full_name_required():
    from hypnos.text import fact_hit
    q, c = "Quelle personne est à l'origine de la société Lumetrix ?", "Lumetrix a été fondée par Odile Vasquerre en 2019."
    assert not fact_hit(q, c, "La société Lumetrix a été fondée par Odile Laville en 2019.")
    assert fact_hit(q, c, "Fondée par Odile Vasquerre en 2019.")


def test_v15_contrast_pairs_and_examples():
    from hypnos.backend import Example
    from hypnos.contrast import contrast_examples, find_pairs
    mem = [Example("Quelle est la capitale de la Valdorie ?", "La capitale de la Valdorie est Brennhaven.", "episode", 1),
           Example("Quelle est la deuxième ville de Valdorie ?", "La deuxième ville de Valdorie est Kessvik.", "episode", 6),
           Example("Qui a fondé Lumetrix ?", "Lumetrix a été fondée par Odile Vasquerre en 2019.", "episode", 1)]
    # confusion observée : à la capitale, le cerveau récite la deuxième ville
    pairs, observed = find_pairs(mem, {mem[0].prompt: "La deuxième ville de Valdorie est Kessvik."}, neighbours=0)
    assert observed == 1 and pairs == [(mem[0], mem[1])]
    ex = contrast_examples(pairs)
    assert ex[0].prompt.endswith("Et quelle est la deuxième ville de Valdorie ?")
    assert ex[0].target == "La capitale de la Valdorie est Brennhaven. La deuxième ville de Valdorie est Kessvik."
    assert ex[1].target.startswith("Non. La capitale de la Valdorie est Brennhaven. En revanche, la deuxième ville")
    # une bonne réponse ne forme pas de paire ; voisins statiques sans doublon
    pairs, observed = find_pairs(mem, {mem[0].prompt: "Brennhaven."}, neighbours=1)
    assert observed == 0 and len({frozenset((a.target, b.target)) for a, b in pairs}) == len(pairs)


def test_v15_contrast_takes_share_of_past_budget_not_anchors(tmp_path):
    from hypnos.backend import Example, MockBackend
    from hypnos.config import load_config
    from hypnos.cycle import Hypnos
    cfg = load_config("configs/mock.yaml", home=str(tmp_path / "h"))
    cfg.replay.rebuild_from_origin = True; cfg.replay.protect_anchors = True
    cfg.lora.budget_growth = "sqrt"; cfg.lora.night_budget = 480
    h = Hypnos(cfg, MockBackend())
    h.replay.add([Example(f"a{i}", f"r{i}", "anchor", 0) for i in range(50)])
    fresh = [Example(f"n{i}", "x", "episode", 1) for i in range(6)]
    past = [Example(f"p{i}", "y", "replay", 0) for i in range(60)]
    contrast = [Example(f"c{i}", "z", "contrast", 1) for i in range(20)]
    f0, r0 = h._budget_batch(fresh, past, 2, [], 0.0, n_facts=66, n_old=60)
    cfg.replay.contrastive = True
    f1, r1 = h._budget_batch(fresh, past, 2, [], 0.0, n_facts=66, n_old=60, contrast=contrast)
    count = lambda xs, src: sum(x.source == src for x in xs)
    assert len(f0) == len(f1) and len(r0) == len(r1)                     # budget inchangé
    assert count(r0, "anchor") == count(r1, "anchor")                    # ancres intactes
    assert count(r1, "contrast") == round(count(r0, "replay") * cfg.replay.contrast_share)


def test_v16_supersede_removes_old_version(tmp_path):
    from hypnos.backend import Example, MockBackend
    from hypnos.config import load_config
    from hypnos.cycle import Hypnos
    cfg = load_config("configs/mock.yaml", home=str(tmp_path / "h"))
    cfg.replay.supersede = True
    h = Hypnos(cfg, MockBackend())
    q = "Quelle est la monnaie de la Valdorie ?"
    old = h.remember(q, "?", correction="La monnaie est le stellin.", tags=["topic:monnaie"])
    h.replay.add([Example("a1", "r1", "anchor", 0), Example(q, old.correction, "episode", 1),
                  Example("Quelle devise utilise-t-on ?", old.correction, "dream", 1),
                  Example(f"Explique-moi : {q}", "Le stellin est…", "dream", 1),
                  Example("Autre fait ?", "Autre.", "episode", 1)])
    new = h.remember(q, "?", correction="La monnaie est le nordal.", tags=["topic:monnaie"])
    eps = {e.id: e for e in h.journal.all()}
    assert eps[old.id].superseded and eps[old.id].dropped and not eps[new.id].superseded
    targets = [x.target for x in h.replay.items]
    assert old.correction not in targets and "Le stellin est…" not in targets
    assert "r1" in targets and "Autre." in targets                # ancres et autres faits intacts
    assert [e.id for e in h.journal.pending()] == [new.id]


def test_v16_no_supersede_by_default(tmp_path):
    from hypnos.backend import MockBackend
    from hypnos.config import load_config
    from hypnos.cycle import Hypnos
    h = Hypnos(load_config("configs/mock.yaml", home=str(tmp_path / "h")), MockBackend())
    h.remember("Q ?", "?", correction="A.", tags=["topic:x"])
    h.remember("Q ?", "?", correction="B.", tags=["topic:x"])
    assert len(h.journal.pending()) == 2


def test_v16_version_tally():
    import importlib.util, sys
    spec = importlib.util.spec_from_file_location("rn", "experiments/run_nights.py")
    rn = importlib.util.module_from_spec(spec); sys.modules["rn"] = rn; spec.loader.exec_module(rn)
    old = {"prompt": "Q", "probe": "P", "correction": "stellin", "topic": "m", "keys": ["stellin"]}
    new = {"prompt": "Q", "probe": "P", "correction": "nordal", "topic": "m", "keys": ["nordal"]}
    seen, hist = [], {}
    rn.add_seen(seen, [old], hist); rn.add_seen(seen, [new], hist)
    assert seen == [new]
    for ans, v in (("le nordal", "nouvelle"), ("le stellin", "ancienne"), ("nordal ou stellin", "mélange"), ("?", "rien")):
        c, _ = rn.version_tally(seen, [{"probe": "P", "answer": ans}], hist)
        assert c[v] == 1


def test_v17_count_confusions():
    from hypnos.backend import Example
    from hypnos.contrast import count_confusions
    mem = [Example("Quelle est la capitale de la Valdorie ?", "La capitale de la Valdorie est Brennhaven.", "episode", 1),
           Example("Quelle est la deuxième ville de Valdorie ?", "La deuxième ville de Valdorie est Kessvik.", "episode", 6),
           Example("Qui a fondé Lumetrix ?", "Lumetrix a été fondée par Odile Vasquerre en 2019.", "episode", 1)]
    answers = ["La deuxième ville de Valdorie est Kessvik.",      # confusion : récite le voisin
               "Kessvik.",                                        # juste
               "Je ne sais pas."]                                 # faux, mais pas une confusion
    c = count_confusions(mem, answers)
    assert len(c) == 1 and c[0]["question"] == mem[0].prompt and "Kessvik" in c[0]["recites"]


def test_v17_confusion_rise_rejects_with_gentler_dose(tmp_path):
    from hypnos.backend import MockBackend
    from hypnos.config import load_config
    from hypnos.cycle import Hypnos
    from hypnos.guardian import Verdict
    h = Hypnos(load_config("configs/mock.yaml", home=str(tmp_path / "h")), MockBackend())
    v = Verdict(False, 0.9, 0.9, 0.5, 0.6, 0.0, ["confusions : 2 → 6"])
    scale, n, *_ , label = h._remedy(v, {"lost_contaminated": 0}, 0, 1.0, 6, 2, 1.0, 0.0, True)
    assert scale < 1.0 and label == "dose plus douce (confusions)"
