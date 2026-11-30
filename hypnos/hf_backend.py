"""Le vrai cerveau : transformers + PEFT, compatible CUDA et ROCm (AMD).

Sur une Radeon RDNA 3 grand public (RX 7700 XT / 7800 XT, gfx1101), PyTorch
ROCm fonctionne en général avec :
    export HSA_OVERRIDE_GFX_VERSION=11.0.0
Côté PyTorch, un GPU ROCm s'appelle quand même "cuda".
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path

from .backend import Backend, Example
from .config import LoraConfig, ModelConfig

import logging as _logging

# Avertissements sans effet pour HYPNOS (pas de torch.compile, pas de quantification 4 bits) :
# « triton not found », « origami disabled », « No prebuilt binary for ROCm … ».
for _name in ("torch.utils.flop_counter", "torch._inductor", "bitsandbytes"):
    _logging.getLogger(_name).setLevel(_logging.ERROR)

try:
    import torch
    import torch.nn.functional as F
    from peft import LoraConfig as PeftLoraConfig
    from peft import PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer
except ImportError as e:  # pragma: no cover
    raise ImportError(
        "Le backend 'hf' nécessite torch, transformers et peft : pip install -e '.[hf]'"
    ) from e


_DTYPES = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}


class HFBackend(Backend):
    def __init__(self, cfg: ModelConfig):
        self.cfg = cfg
        self.tok = AutoTokenizer.from_pretrained(cfg.name)
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        kwargs = {"dtype": _DTYPES[cfg.dtype]}
        if cfg.load_in_4bit:
            from transformers import BitsAndBytesConfig
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_compute_dtype=_DTYPES[cfg.dtype], bnb_4bit_quant_type="nf4"
            )
        if cfg.device == "auto":
            kwargs["device_map"] = "auto"
        self.model = AutoModelForCausalLM.from_pretrained(cfg.name, **kwargs)
        if cfg.device not in ("auto",):
            self.model.to(cfg.device)
        self.model.eval()
        self.current_adapter = None

    @property
    def device(self):
        return next(self.model.parameters()).device

    # -- formatage ---------------------------------------------------------
    def _prompt_ids(self, prompt: str) -> list[int]:
        msgs = [{"role": "system", "content": self.cfg.system_prompt}, {"role": "user", "content": prompt}]
        if getattr(self.tok, "chat_template", None):
            text = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        else:
            text = f"{self.cfg.system_prompt}\n\nUtilisateur : {prompt}\nAssistant : "
        return self.tok(text, add_special_tokens=False)["input_ids"]

    def _pair(self, prompt: str, target: str, eos: bool = True) -> tuple[list[int], list[int]]:
        p = self._prompt_ids(prompt)
        t = self.tok(target, add_special_tokens=False)["input_ids"] + ([self.tok.eos_token_id] if eos else [])
        ids = (p + t)[: self.cfg.max_seq_len]
        labels = ([-100] * len(p) + t)[: self.cfg.max_seq_len]
        return ids, labels

    # -- inférence ---------------------------------------------------------
    @torch.no_grad()
    def generate(self, prompt, max_new_tokens=256, temperature=0.0):
        ids = torch.tensor([self._prompt_ids(prompt)], device=self.device)
        kw = {"max_new_tokens": max_new_tokens, "pad_token_id": self.tok.pad_token_id}
        if temperature > 0:
            kw.update(do_sample=True, temperature=temperature, top_p=0.95)
        else:
            kw.update(do_sample=False)
        out = self.model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), **kw)
        return self.tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True).strip()

    @torch.no_grad()
    def nll(self, prompt, target, eos: bool = True):
        ids, labels = self._pair(prompt, target, eos)
        ids_t = torch.tensor([ids], device=self.device)
        lab_t = torch.tensor([labels], device=self.device)
        loss = self.model(input_ids=ids_t, labels=lab_t).loss
        return float(loss) if math.isfinite(float(loss)) else 10.0

    # -- inférence par lots (batched) ---------------------------------------
    def _chunks(self, items):
        bs = max(1, int(getattr(self.cfg, "gen_batch_size", 1) or 1))
        for i in range(0, len(items), bs):
            yield items[i:i + bs]

    @torch.no_grad()
    def generate_batch(self, prompts, max_new_tokens=256, temperature=0.0):
        """Génère plusieurs réponses en parallèle (left padding, comme le veut la génération)."""
        if not prompts:
            return []
        if getattr(self.cfg, "gen_batch_size", 1) <= 1:
            return super().generate_batch(prompts, max_new_tokens, temperature)
        kw = {"max_new_tokens": max_new_tokens, "pad_token_id": self.tok.pad_token_id}
        if temperature > 0:
            kw.update(do_sample=True, temperature=temperature, top_p=0.95)
        else:
            kw.update(do_sample=False)
        # On groupe des questions de MÊME longueur : presque pas de padding, donc presque aucun
        # écart numérique avec la génération une à une (et moins de calcul perdu).
        encoded = [self._prompt_ids(p) for p in prompts]
        order = sorted(range(len(encoded)), key=lambda i: len(encoded[i]))
        out_by_index: dict[int, str] = {}
        for chunk in self._chunks(order):
            seqs = [encoded[i] for i in chunk]
            width = max(len(x) for x in seqs)
            pad = self.tok.pad_token_id
            ids = torch.tensor([[pad] * (width - len(x)) + x for x in seqs], device=self.device)
            att = torch.tensor([[0] * (width - len(x)) + [1] * len(x) for x in seqs], device=self.device)
            out = self.model.generate(input_ids=ids, attention_mask=att, **kw)
            for i, row in zip(chunk, out):
                out_by_index[i] = self.tok.decode(row[width:], skip_special_tokens=True).strip()
        return [out_by_index[i] for i in range(len(prompts))]

    @torch.no_grad()
    def nll_batch(self, pairs, eos: bool = True):
        """NLL moyenne par token de chaque cible, calculée en parallèle (right padding)."""
        if not pairs:
            return []
        if getattr(self.cfg, "gen_batch_size", 1) <= 1 or not getattr(self.cfg, "batch_nll", False):
            return super().nll_batch(pairs, eos)
        allenc = [self._pair(p, t, eos) for p, t in pairs]
        order = sorted(range(len(allenc)), key=lambda i: len(allenc[i][0]))
        res_by_index: dict[int, float] = {}
        for chunk in self._chunks(order):
            encoded = [allenc[i] for i in chunk]
            width = max(len(i) for i, _ in encoded)
            pad = self.tok.pad_token_id
            ids = torch.tensor([i + [pad] * (width - len(i)) for i, _ in encoded], device=self.device)
            att = torch.tensor([[1] * len(i) + [0] * (width - len(i)) for i, _ in encoded], device=self.device)
            lab = torch.tensor([l + [-100] * (width - len(l)) for _, l in encoded], device=self.device)
            tgt = lab[:, 1:]
            mask = tgt != -100
            core = self.model.get_base_model() if isinstance(self.model, PeftModel) else self.model
            if hasattr(core, "model") and hasattr(core, "lm_head"):
                # Mémoire : on ne calcule les logits (vocabulaire de 150 000 mots) qu'aux positions
                # de la réponse, pas sur toute la séquence × tout le lot.
                hidden = core.model(input_ids=ids, attention_mask=att).last_hidden_state[:, :-1]
                logits = core.lm_head(hidden[mask]).float()
            else:
                logits = self.model(input_ids=ids, attention_mask=att).logits[:, :-1][mask].float()
            lp = F.cross_entropy(logits, tgt[mask], reduction="none")
            rows = mask.nonzero()[:, 0]
            sums = torch.zeros(len(encoded), device=self.device).index_add_(0, rows, lp)
            per = sums / mask.sum(1).clamp(min=1)
            for i, v in zip(chunk, per.tolist()):
                res_by_index[i] = v if math.isfinite(v) else 10.0
        return [res_by_index[i] for i in range(len(pairs))]

    # -- adaptateurs -------------------------------------------------------
    def _strip(self):
        if isinstance(self.model, PeftModel):
            self.model = self.model.unload()

    def load_adapter(self, path):
        self._strip()
        if path:
            self.model = PeftModel.from_pretrained(self.model, path, is_trainable=False)
        self.model.eval()
        self.current_adapter = path

    def _loss(self, model, ids, att, lab, is_anchor, lora: LoraConfig):
        """Entropie croisée sur les souvenirs + λ · KL(origine ‖ élève) sur les ancres.

        Le professeur est le modèle d'ORIGINE : mêmes poids, adaptateur LoRA désactivé.
        Sur une ancre, l'élève ne doit pas seulement reproduire une phrase : il doit garder
        toute la distribution de probabilités de l'origine, mot par mot (Learning without
        Forgetting, Li & Hoiem 2016).

        Économie de mémoire : les logits (≈152 000 valeurs par position) ne sont passés en
        float32 et normalisés QUE sur les positions de la réponse, jamais sur le prompt."""
        logits = model(input_ids=ids, attention_mask=att).logits[:, :-1]      # bf16, non copié
        tgt = lab[:, 1:]
        mask = tgt != -100
        use_kl = lora.kl_weight > 0
        ce_rows = ~is_anchor if use_kl else torch.ones_like(is_anchor)
        ce_mask = mask & ce_rows[:, None]
        loss = None
        if ce_mask.any():
            ce = F.cross_entropy(logits[ce_mask].float(), tgt[ce_mask])
            loss = ce
            self._stat("ce", float(ce.detach()))
        if use_kl and is_anchor.any():
            kl_mask = mask & is_anchor[:, None]
            rows = is_anchor.nonzero(as_tuple=True)[0]
            with torch.no_grad(), model.disable_adapter():
                t_logits = model(input_ids=ids[rows], attention_mask=att[rows]).logits[:, :-1]
                teacher = t_logits[kl_mask[rows]].float()
                del t_logits
            if teacher.numel():
                T = lora.kl_temperature
                student = logits[kl_mask].float()
                kl = F.kl_div(F.log_softmax(student / T, -1), F.log_softmax(teacher / T, -1),
                              log_target=True, reduction="batchmean") * (T * T)
                loss = kl * lora.kl_weight if loss is None else loss + lora.kl_weight * kl
                self._stat("kl", float(kl.detach()))
        if loss is None:                    # lot sans aucune cible (cas limite) : pas de gradient
            loss = logits.sum() * 0.0
        return loss

    def _stat(self, key: str, value: float) -> None:
        s = self.last_stats.setdefault(key, [0.0, 0])
        s[0] += value; s[1] += 1

    def train(self, examples: list[Example], out_dir: str, init_adapter, lora: LoraConfig) -> str:
        self.last_stats: dict = {}
        previous = self.current_adapter
        self._strip()
        if init_adapter:
            model = PeftModel.from_pretrained(self.model, init_adapter, is_trainable=True)
        else:
            model = get_peft_model(self.model, PeftLoraConfig(
                r=lora.r, lora_alpha=lora.alpha, lora_dropout=lora.dropout,
                target_modules=lora.target_modules, task_type="CAUSAL_LM",
            ))
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
        checkpointing = bool(getattr(lora, "gradient_checkpointing", False))
        if checkpointing:
            # Recalcule les activations au lieu de les garder : ce qui permet un modèle 3B sur 12 Go.
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            model.config.use_cache = False
        model.train()

        rng = random.Random(lora.seed)
        # Les ancres (culture générale) sont apprises par DISTILLATION vers le modèle d'origine
        # si kl_weight > 0 ; les souvenirs, par entropie croisée classique.
        pairs = [(*self._pair(e.prompt, e.target), e.source == "anchor") for e in examples]
        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=lora.lr, weight_decay=lora.weight_decay)
        steps_total = max(1, math.ceil(len(pairs) * lora.epochs / (lora.batch_size * lora.grad_accum)))
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: max(0.0, 1 - s / steps_total))

        step = 0
        for _ in range(lora.epochs):
            rng.shuffle(pairs)
            for i in range(0, len(pairs), lora.batch_size):
                batch = pairs[i : i + lora.batch_size]
                width = max(len(x) for x, _, _ in batch)
                pad = self.tok.pad_token_id
                ids = torch.tensor([x + [pad] * (width - len(x)) for x, _, _ in batch], device=self.device)
                lab = torch.tensor([y + [-100] * (width - len(y)) for _, y, _ in batch], device=self.device)
                att = torch.tensor([[1] * len(x) + [0] * (width - len(x)) for x, _, _ in batch], device=self.device)
                is_anchor = torch.tensor([a for _, _, a in batch], device=self.device)
                loss = self._loss(model, ids, att, lab, is_anchor, lora) / lora.grad_accum
                loss.backward()
                step += 1
                if step % lora.grad_accum == 0:
                    torch.nn.utils.clip_grad_norm_(params, 1.0)
                    opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
        if step % lora.grad_accum:
            opt.step(); opt.zero_grad(set_to_none=True)

        if checkpointing:
            model.gradient_checkpointing_disable()
            model.config.use_cache = True              # la génération redevient rapide
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        model.save_pretrained(out_dir)
        (Path(out_dir) / "train_stats.json").write_text(json.dumps(self.last_stats), encoding="utf-8")
        self.model = model.unload()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        self.load_adapter(previous)
        return out_dir
