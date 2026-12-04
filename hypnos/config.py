"""Configuration d'HYPNOS, chargée depuis un YAML."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path

import yaml


@dataclass
class ModelConfig:
    name: str = "Qwen/Qwen2.5-1.5B-Instruct"
    dtype: str = "bfloat16"          # bfloat16 | float16 | float32
    load_in_4bit: bool = False       # bitsandbytes : support ROCm encore fragile
    device: str = "auto"
    max_seq_len: int = 1024
    gen_batch_size: int = 16         # questions traitées en parallèle (1 = une à la fois, comme avant)
    batch_nll: bool = False          # NLL par lots : mesuré plus LENT sur RX 7700 XT (padding), donc désactivé
    system_prompt: str = "Tu es un assistant précis et honnête. Réponds en français."


@dataclass
class LoraConfig:
    r: int = 16
    alpha: int = 32
    dropout: float = 0.05
    target_modules: list[str] = field(
        default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj"]
    )
    lr: float = 1e-4
    epochs: int = 2
    batch_size: int = 4
    grad_accum: int = 4
    weight_decay: float = 0.0
    min_examples: int = 0         # répète le lot jusqu'à cette taille (comparaisons à effort égal)
    kl_weight: float = 0.0        # distillation KL vers le modèle d'origine sur les ancres (0 = désactivée)
    night_budget: int = 0         # reconstruction : exemples vus par nuit, constant (0 = croît avec les souvenirs)
    new_share: float = 0.6        # part du budget « faits » réservée aux faits NOUVEAUX
    budget_growth: str = "fixed"  # fixed | sqrt : budget × √(faits en mémoire / faits_ref)
    budget_ref_facts: int = 6     # nombre de faits pour lequel night_budget est calibré (nuit 1)
    fact_exposure: int = 0        # v1.4 : plancher d'exemples PAR ANCIEN FAIT (0 = désactivé) — contre la dilution en 1/√n
    gradient_checkpointing: bool = False  # économise la VRAM (modèles ≥ 3B sur 12 Go), ~20-30 % plus lent
    kl_temperature: float = 1.0
    seed: int = 0


@dataclass
class HippocampusConfig:
    """Tri des souvenirs : qu'est-ce qui mérite d'être consolidé cette nuit ?"""
    max_episodes: int = 64
    w_surprise: float = 1.0      # le modèle ne connaissait pas la bonne réponse
    w_feedback: float = 1.5      # l'utilisateur a corrigé ou noté
    w_novelty: float = 0.5       # rien de semblable en mémoire longue
    min_score: float = 0.25
    dedup_threshold: float = 0.8
    max_attempts: int = 3        # nuits ratées avant d'abandonner un souvenir


@dataclass
class DreamConfig:
    enabled: bool = True
    paraphrases: int = 3
    questions: int = 1
    explanations: int = 1
    scenarios: int = 1
    temperature: float = 0.8
    max_new_tokens: int = 200
    min_keyterm_recall: float = 0.5  # un rêve doit rester fidèle au souvenir


@dataclass
class ReplayConfig:
    enabled: bool = True
    capacity: int = 2000
    ratio: float = 1.0               # exemples rejoués par exemple nouveau
    anchor_share: float = 0.75       # part du rejeu réservée à la culture générale
    rebuild_from_origin: bool = False  # chaque nuit : LoRA NEUF depuis le modèle d'origine
    dreams_per_memory: int = -1      # rêves réentraînés par souvenir consolidé (-1 = tous, comme un fait nouveau)
    past_repeat_start: int = 1       # révision des anciens faits au 1er essai (×2 = remède appliqué d'emblée)
    protect_anchors: bool = False    # v1.4 : les ancres ne sont jamais rognées par la révision des anciens faits
    max_past_repeat: int = 0         # v1.4 : plafond de la révision des anciens faits (0 = sans plafond)
    supersede: bool = False          # v1.6 : une correction « topic:X » remplace les anciennes du même sujet
    contrastive: bool = False        # v1.5 : rêves contrastifs entre souvenirs voisins (anti-confusion)
    contrast_neighbours: int = 1     # v1.5 : voisins statiques par souvenir (en plus des confusions observées)
    contrast_share: float = 0.2      # v1.5 : part de la révision des anciens faits donnée aux paires contrastives
    template_anchors: bool = False   # ancres RÉELLES de même gabarit que les faits appris (distillées en priorité)
    templates_per_fact: int = 6
    template_share: float = 0.5      # part des ancres réservée aux ancres de gabarit
    anchors_file: str = "data/anchors.txt"                 # réponses longues (style, raisonnement)
    factual_anchors_file: str = "data/anchors_factual.txt"  # réponses courtes et factuelles


@dataclass
class GuardianConfig:
    enabled: bool = True
    retention_suite: str = "data/retention_suite.jsonl"
    max_retention_drop: float = 0.02
    max_drift: float = 0.15          # dérive moyenne de NLL sur les ancres
    min_learning_gain: float = 0.01  # il faut apprendre quelque chose pour être adopté
    learn_threshold: float = 0.6     # rappel de termes-clés pour compter « appris »
    anchor_samples: int = 60
    max_new_tokens: int = 96
    max_retention_nll: float | None = None   # hausse max de NLL des bonnes réponses (None = non vérifié)
    max_total_drop: float = 0.06             # budget de perte cumulée par rapport au modèle d'origine
    calibration_file: str = "runs/calibration.json"  # écrit par experiments/calibrate.py
    max_past_drop: float = 0.1       # perte max sur les souvenirs DÉJÀ consolidés
    watch_confusions: bool = False   # v1.7 : compter les souvenirs « confondus » (le modèle récite un fait voisin)
    max_confusion_rise: int = 0      # v1.7 : refuser la nuit si les confusions montent d'au moins N (0 = suivre seulement)


@dataclass
class DosageConfig:
    """Dosage automatique : le cerveau règle lui-même la profondeur de son sommeil.
    Nuit rejetée pour oubli → on recommence avec un lr plus faible, puis avec moins de souvenirs.
    Nuit réussie du premier coup → la suivante sera un peu plus intense."""
    enabled: bool = True
    max_tries: int = 3
    backoff: float = 0.7
    boost: float = 1.1
    min_scale: float = 0.3
    max_scale: float = 1.5
    carry_rejected: bool = True      # v1.4 : False = une nuit rejetée ne baisse pas la dose des nuits suivantes
    contamination_remedy: int = 0    # v1.4 : si ≥ N questions perdues avec un nom fictif → plus d'ancres de gabarit


@dataclass
class HypnosConfig:
    home: str = "./hypnos_home"
    backend: str = "hf"              # hf | mock
    model: ModelConfig = field(default_factory=ModelConfig)
    lora: LoraConfig = field(default_factory=LoraConfig)
    hippocampus: HippocampusConfig = field(default_factory=HippocampusConfig)
    dreams: DreamConfig = field(default_factory=DreamConfig)
    replay: ReplayConfig = field(default_factory=ReplayConfig)
    guardian: GuardianConfig = field(default_factory=GuardianConfig)
    dosage: DosageConfig = field(default_factory=DosageConfig)

    @property
    def home_path(self) -> Path:
        return Path(self.home)

    def to_dict(self) -> dict:
        return asdict(self)


def _fill(cls, data: dict | None):
    obj = cls()
    for f in fields(cls):
        if data and f.name in data:
            cur = getattr(obj, f.name)
            val = data[f.name]
            setattr(obj, f.name, _fill(type(cur), val) if is_dataclass(cur) else val)
    return obj


def load_config(path: str | Path | None = None, **overrides) -> HypnosConfig:
    data = {}
    if path:
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    data.update(overrides)
    return _fill(HypnosConfig, data)
