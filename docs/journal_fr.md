# 🌙 HYPNOS : un LLM qui apprend en dormant

> Le jour, il vit. La nuit, il rêve. Au matin, il est un peu plus savant, et il n'a rien oublié.

Les LLM sont figés après leur entraînement. Si on les ré-entraîne sur du neuf, ils oublient l'ancien :
c'est l'**oubli catastrophique**. HYPNOS donne à un petit modèle open source un **cycle jour/nuit**
qui tourne sur un seul GPU grand public, y compris AMD avec ROCm.

```
          JOUR                                           NUIT
┌────────────────────────┐     ┌────────────────────────────────────────────────────────┐
│ discussion             │     │ 1. HIPPOCAMPE  trie : surprise × retour × nouveauté    │
│ corrections  /corrige  │ ──> │ 2. RÊVES       reformule, questionne, explique,        │
│ notes        /+  /-    │     │                applique (filtrés pour rester fidèles)  │
│ → journal.jsonl        │     │ 3. REPLAY      révise l'ancien + anchors d'origine     │
└────────────────────────┘     │ 4. LoRA        consolide dans un adapter               │
                               │ 5. GUARDIAN    examen avant/après :                    │
                               │    retention · apprentissage · drift des anchors       │
                               │    [OK] adopté   ou   [X] cauchemar (rejeté, archivé)  │
                               └────────────────────────────────────────────────────────┘
```

## Résultats principaux (Qwen2.5-1.5B-Instruct, RX 7700 XT, 5 nights, 30 facts fictifs, 3 seeds)

| Stratégie | Facts recalled au jour 5 (*paraphrased probes*) | Retention au jour 5 (origine 0,86) | Nights accepted |
|---|---|---|---|
| Naive fine-tuning (1 seed) | 5/30 | 0,45 | — |
| HYPNOS, fixed night budget (1 seed) | 7/30 (saturation dès night 4) | 0,87 | 3/5 |
| **HYPNOS, sqrt budget, seed 0** | 23/30 | 0,89 | 5/5 |
| **HYPNOS, sqrt budget, seed 1** | 13/30 | 0,85 | 4/5 |
| **HYPNOS, sqrt budget, seed 2** | 25/30 | 0,83 | 5/5 |
| **HYPNOS, sqrt budget — mean ± std** | **20,3 ± 6,4 / 30** | **0,86 ± 0,03** | **14/15** |
| HYPNOS, sqrt budget + past replay ×2 (`hypnos_sqrt_x2`), seed 0 | 25/30 | 0,89 | 5/5 (nights 3-5 en 2 essais) |
| HYPNOS, sqrt budget + past replay ×2 (`hypnos_sqrt_x2`), seed 1 | 20/30 | 0,87 | 5/5 (toutes en 1 essai) |
| HYPNOS, sqrt budget + past replay ×2 (`hypnos_sqrt_x2`), seed 2 | 18/30 | 0,89 | 5/5 (toutes en 1 essai) |
| **HYPNOS x2 — mean ± std (3 seeds)** | **21,0 ± 3,6 / 30** | **0,88 ± 0,01** | **15/15** |

- **Retention préservée** sur les 3 seeds (0,83 à 0,89), contre 0,45 pour le naive fine-tuning.
- **Facts accumulés nuit après nuit** ; après night 3, les 3 seeds sont très proches (11, 13, 12 sur 18).
- **Template contamination quasi nulle** : 2 questions perdues avec un nom fictif sur 15 nights.
- **Limite** : au-delà de ~18–24 facts, le premier essai décroche presque toujours des anciens faits ;
  le *remedy* « révision des anciens faits ×2 » (une ou deux fois) fait passer la night. Forte variance
  du score final (13 à 25).
- **Limites de validité** : 3 seeds, 30 facts, un modèle de 1,5B, scoring lexical (keyword recall).


## Installation

```bash
pip install -e ".[hf,dev]"
# GPU AMD RDNA 3 (RX 7700 XT / 7800 XT) : installer PyTorch ROCm (voir pytorch.org), puis
export HSA_OVERRIDE_GFX_VERSION=11.0.0
```

Pour tester toute la mécanique **sans GPU ni modèle**, utilisez `-c configs/mock.yaml`
(cerveau factice), comme le font les tests : `pytest -q`.

## Utilisation

```bash
hypnos -c configs/rx7700xt.yaml init                 # photographie les anchors sur le modèle d'origine
hypnos -c configs/rx7700xt.yaml chat                 # le jour : discuter, /corrige, /+, /-
hypnos -c configs/rx7700xt.yaml teach --file faits.jsonl --ask
hypnos -c configs/rx7700xt.yaml sleep                # la nuit
hypnos -c configs/rx7700xt.yaml status
hypnos -c configs/rx7700xt.yaml rollback 3           # revenir au cerveau de la nuit 3
```

Pour qu'il dorme vraiment la nuit : `crontab -e` puis
`0 3 * * * cd ~/hypnos && hypnos -c configs/rx7700xt.yaml sleep >> nuits.log 2>&1`.

Chaque nuit écrit `hypnos_home/reports/night_XXXX.json` et une ligne dans `metrics.csv`.

## L'expérience qui compte

Résultat principal (3 seeds) :

```bash
python experiments/calibrate.py -c configs/rx7700xt.yaml          # une fois : noise floor → tolérances du guardian
python experiments/run_nights.py -c configs/rx7700xt.yaml --fresh --out runs/sqrt_seed1 --strategies hypnos_sqrt --seed 1
```

Version historique :

```bash
python experiments/run_nights.py -c configs/rx7700xt.yaml --fresh \
  --strategies hypnos no_dreams no_replay no_guardian naive rag
```

`data/monde_fictif.jsonl` contient 30 faits sur un pays et une entreprise **inventés** (la Valdorie,
Lumetrix). Le modèle ne peut donc pas les connaître d'avance. Chaque jour il en découvre 6, se fait
corriger, puis dort. On mesure ensuite :

- **l'apprentissage** sur des questions *reformulées* (champ `probe`), jamais vues à l'entraînement :
  on mesure la généralisation, pas le par cœur ;
- **la retention** sur une suite de culture générale figée.

La question scientifique : **HYPNOS apprend-il autant que le naive fine-tuning tout en oubliant aussi
peu que le RAG ?** Les ablations disent quelle pièce sert vraiment.

Pour aller au-delà des 5 jours fournis, ajoutez des jours au fichier (`"day": 6`, …) ou branchez
votre propre flux, par exemple de la jurisprudence récente.

> ⚠️ Le cerveau factice (`mock`) ne prouve rien : il sert seulement à vérifier que la machinerie
> fonctionne. Il simule l'oubli par une règle écrite à la main, et le RAG n'y a aucun sens.
> Seuls les chiffres obtenus avec un vrai modèle comptent.

## Trouver la bonne dose

```bash
python experiments/sweep.py -c configs/rx7700xt.yaml
```

Les rêves sont générés une seule fois, puis plusieurs doses (`lr:époques:rang:replay`) sont entraînées
sur exactement les mêmes données. Le script affiche un tableau apprentissage / culture générale /
drift, et marque d'un ✅ les doses qui tombent dans la fenêtre « apprend sans oublier ».

## Journal de bord (Qwen2.5-1.5B, RX 7700 XT, Windows + ROCm)

| Essai | Réglage | Faits appris (reformulés) | Culture générale | Constat |
|---|---|---|---|---|
| 2 | LoRA attention seule, lr 2e-4, 3 ép. | 0/6 | intacte | **la forme sans le fond** : il passe de « je ne sais pas » à des inventions sûres d'elles |
| 3 | + couches MLP, r 32, lr 3e-4, 5 ép. | 6/6 | 14/20 | les faits vivent dans les MLP ; dose trop forte |
| 4 | MLP, r 32, lr 2e-4, 3 ép., replay ×2 | 6/6 | 15/20 | effondrement de style (« Le X de Y est Z »), une réponse bascule en chinois |
| 5 | MLP, r 16, lr 1e-4, 2 ép. | 0/6 | 17/20 | dose trop faible ; une suite de 20 questions est trop bruitée → passage à 100 |

**Balayage 1** (6 doses, 100 questions, 120 anchors *longues*) : toutes les doses qui apprennent font perdre
~8 points de culture générale (0,86 → 0,78), alors que la drift sur les anchors longues reste quasi nulle,
et un replay ×3 ne fait pas mieux que ×2. **L'oubli est spécifique au format** : apprendre des faits courts
écrase des faits courts. Hypothèse en test : *le replay doit avoir le format de ce qu'on apprend* →
ajout de 120 anchors factuelles (`data/anchors_factual.txt`, sans recouvrement avec l'examen).

**Balayage 2** (+ 120 anchors factuelles) : à dose égale `2e-4:3:16:3`, la perte de culture générale passe
de 8 à **2 points** et l'apprentissage monte de 0,67 à 0,83. Hypothèse confirmée sur ce tirage : **un replay
n'est efficace que s'il a le format de ce qu'on apprend.**

**5 jours, v0.3** : la même dose passe de justesse ou casse selon le tirage (perte de 4 points la nuit 1,
pour une tolérance de 3). Chaque nuit rejetée laisse ses souvenirs en attente : **effet boule de neige**
(6 → 12 → 18 faits par nuit, apprentissage 0,50 → 0,94, culture 0,82 → 0,71, drift 0,03 → 0,26).
→ v0.4 : **petites bouchées** (6 souvenirs par nuit au plus) et **adaptive dosing** : une nuit
rejetée pour oubli est recommencée avec un lr × 0,7, puis avec moitié moins de souvenirs ; la dose
qui marche est retenue pour la nuit suivante, et augmentée de 10 % après une nuit réussie du premier coup.

**5 jours, v0.4** (adaptive dosing, naïf à effort égal) :

| | Faits retenus (reformulés) | Culture générale |
|---|---|---|
| origine | 0/30 | 0,86 |
| naïf (160 exemples/nuit, sans protection) | 5/30 | **0,45** (0,66 → 0,48 → 0,41 → 0,41 → 0,45) |
| HYPNOS v0.4 | 0/30 | 0,86 (15 nuits rejetées sur 15) |

Le naïf montre l'oubli catastrophique dans sa forme pure : −20 points dès la première nuit, et il retient
de moins en moins ce qu'on lui enseigne. HYPNOS se protège mais n'apprend rien : la dose oscille entre
« apprend et oublie » et « n'apprend rien ». Indice décisif : des essais **sans rien apprendre** perdent
quand même 2 à 6 questions → hypothèse d'un **noise floor** de la mesure, sous lequel le
guardian (tolérance 3) ne peut jamais dire oui.
→ v0.5 : **control run** (`experiments/calibrate.py`, entraînement sans aucun fait nouveau),
**thermomètre graduel** (NLL des bonnes réponses), tolérances calibrées sur le plancher, et **budget de perte
cumulée** par rapport au modèle d'origine pour que le bruit toléré ne s'accumule pas.

**Témoin (v0.5)** : 3 entraînements sans aucun fait nouveau → perte de 1 à 2 questions, NLL graduelle
inchangée (+0,002). Le noise floor est petit : **l'hypothèse du plancher est réfutée**, les faits
nouveaux abîment vraiment. Tolérances calibrées : perte 3 points, NLL +0,027.

**5 jours, v0.5** (guardian calibré) : **première nuit adoptée** — 4/6 faits (paraphrased probes) pour
−3 points de culture générale (naïf : 3/6 pour −20). Les 4 faits restent sus jusqu'au jour 5. Mais les nuits
2 à 5 sont rejetées : entraînée **par-dessus** le LoRA de la veille, la nuit 2 abîme deux fois plus
(NLL +0,055) que la nuit 1 depuis l'origine (+0,024) avec une dose deux fois plus faible.
→ v0.6 : **reconstruction depuis l'origine** — chaque nuit, un LoRA neuf réapprend tous les souvenirs
consolidés + les nouveaux + la culture générale ; part fixe d'anchors dans le replay (75 %) ; le guardian
rejette aussi une nuit qui fait oublier les faits déjà consolidés.

**Nuit 1, v0.6** (même dose et même départ que la nuit adoptée en v0.5, seuls les rêves changent) : NLL
+0,055 au lieu de +0,024. **À dose égale, l'oubli varie du simple au double selon le tirage des rêves** :
la fenêtre « apprend sans oublier » est plus étroite que le hasard. Les réglages (dose, bouchées,
reconstruction, calibration) ont atteint leur limite.
→ v0.7 : **KL distillation**. Les anchors ne sont plus « récitées » (entropie croisée sur une phrase) : à
chaque pas, le modèle d'origine (même poids, adapter désactivé) sert de professeur, et l'élève doit
garder toute sa distribution de probabilités mot par mot (*Learning without Forgetting*, Li & Hoiem 2016).
Ablation prévue : `hypnos_nokl`.

**Nuit 1, v0.7** (KL λ=1) : 3 essais rejetés. Essai 1 : 6/6 appris, culture 0,86 → 0,72 ; essai 2 (lr −30 %) :
même perte (0,72) ; essai 3 : 0,33 / 0,81. **La perte ne dépend presque pas de la dose** → hypothèse
d'**template interference** : apprendre « Quelle est la capitale de la Valdorie ? → Brennhaven »
abîmerait « Quelle est la capitale de X ? » pour tous les X.
→ Diagnostic : chaque essai enregistre les questions de culture générale qui changent (avant/après) et
signale les noms propres du monde fictif qui s'y glissent (`reports/night_XXXX_tN_retention.json`) ;
`experiments/diff_retention.py` analyse les adapters déjà entraînés.
→ Si confirmé : **template anchors** (`replay.template_anchors`) — pour chaque fait, le modèle
d'origine écrit des questions RÉELLES de même forme et y répond ; elles reçoivent une part fixe (50 %)
des anchors distillées par KL. Jamais identiques à une question de l'examen.

**v0.8, 1 nuit** (KL + template anchors, option d'attention AOTriton activée) : essai 1 à pleine dose →
6/6 appris, culture −1, mais 18 → **6 questions perdues** et 10 → **2 contaminations** par rapport à la v07.
Il reste les gabarits les plus génériques (capitale, monnaie).

**v0.8, 5 jours** : nuit 1 **adoptée**, 5/6 faits sur les paraphrased probes, culture 0,85 (−1). Nuit 2 :
culture **intacte** (0,86 et 0,89, NLL −0,002) avec 6/6 nouveaux faits, mais rejet parce qu'un fait de la
veille décroche (5/6 → 4/6). Deux défauts de conception : les anciens faits n'étaient réentraînés qu'avec
2 rêves, contre 5 ou 6 pour un nouveau ; et le dosage BAISSAIT la dose, alors qu'en reconstruction une
dose faible empêche de réapprendre les anciens faits (essai 3 : anciens faits 0/6).
→ v0.9 : anciens faits réentraînés avec tous leurs rêves ; **dosage selon la cause** — oubli de culture
générale → dose plus douce ; oubli des anciens faits → même dose, révision des anciens faits ×2 ;
rien appris → dose plus forte.

**v0.9, 5 jours** : nuit 1 adoptée à l'identique (5/6, culture 0,85, donc reproductible). Nuit 2, essai 1 :
6/6 nouveaux faits, **anciens faits conservés** (5/6 → 5/6, la correction marche), culture 0,88, NLL +0,0003,
mais **drift 0,37** (seuil 0,15). Cause probable : en reconstruction à nombre d'époques fixe, chaque nuit
fait plus de pas d'entraînement que la précédente (≈ ×2 à la nuit 2, ≈ ×5 à la nuit 5) et éloigne le style
du modèle de l'origine, même quand ses connaissances sont intactes.
→ v1.0 : **fixed night budget** (`lora.night_budget: 480`, une seule passe) : 75 % d'anchors,
25 % de faits, dont 60 % pour les nouveaux et 40 % pour les anciens. La nuit 1 est identique à avant ;
les nuits suivantes ne s'allongent plus. Compromis assumé : un fait nouveau est vu ≈ 1,7 fois par nuit
à partir de la nuit 2, contre 3 auparavant.

**v1.0, nuit 1** : 3 essais rejetés **uniquement par la drift** (0,235 · 0,180 · 0,400, non monotone avec
la dose), culture 0,85, NLL sous le seuil. En cherchant pourquoi : **bug de répartition des anchors
depuis la v0.3**. Le partage « une sur deux » tombait exactement sur l'alternance longue/factuelle :
les 120 anchors FACTUELLES allaient toutes à l'examen (jamais révisées), les 120 LONGUES toutes à la
révision (jamais examinées). Conséquences, corrigées ici :
- ⚠️ **la conclusion du balayage 2 (« le replay au bon format divise l'oubli par 4 ») est invalidée** : les
  anchors factuelles n'ont jamais été révisées ; l'écart observé venait d'autre chose (variabilité, ou deux
  fois plus d'anchors longues différentes). Les premières anchors au bon format sont celles de gabarit (v0.8) ;
- la « drift » mesurait la confiance sur 60 questions factuelles RÉELLES jamais vues : une drift de
  0,2 à 0,4 traduit une template contamination diffuse hors examen, pas un changement de style (mon
  interprétation de la v0.9 était fausse).
→ v1.0.1 : la moitié de CHAQUE type d'ancre va à l'examen, l'autre moitié à la révision. La drift
mesure désormais les deux formats, ce qui impose de **recalibrer**.

**Incident du cache d'anchors (v0.9 → v1.0.1)** : un test lancé avec le cerveau factice écrivait
`runs/anchors_cache.json` (réponses « Je ne sais pas. », même nom de modèle que le vrai), et ce fichier
s'est glissé dans les archives v0.9 et v1.0, remplaçant le vrai cache. Conséquences : **la drift des
courses v0.9 et v1.0 n'a pas de sens** (elle mesurait la probabilité de « Je ne sais pas. ») et les
deux interprétations que j'en ai tirées sont retirées ; la calibration v1.0.1 a appris « Je ne sais
pas. » à tout (culture 0,00). Ne sont PAS affectés : culture générale, NLL graduelle, apprentissage
des faits, template anchors, et tous les résultats jusqu'à la v0.8 incluse.
→ v1.0.2 : le cache mémorise le moteur (un cache du cerveau factice n'est jamais relu par le vrai
modèle) ; les tests n'écrivent plus dans le dossier du projet ; la calibration refuse d'écrire si un
control run sans fait nouveau perd plus de 20 points.

**v1.0.2, 2 jours** (cache réparé, anchors correctement réparties, recalibration : 3 control runs à −2, −3
et +3 questions, NLL stable ; tolérances calculées perte 0,04, NLL 0,034) : **deux nuits adoptées d'affilée,
une première**.

| | Nuit 1 | Nuit 2 |
|---|---|---|
| Verdict | adoptée (1 essai) | adoptée (2 essais : « révision des anciens faits ×2 ») |
| Faits sus, paraphrased probes | 4/6 | 7/12 |
| Nouveaux faits, questions d'origine | 6/6 | 6/6 |
| Culture générale (origine 0,86) | 0,85 | 0,88 |

Les faits s'accumulent sans perte de la veille ni érosion de la culture générale. Limites : un seul tirage,
2 nuits, plusieurs changements simultanés depuis la v0.8 (attribution impossible sans ablations).

**v1.0.2, 5 jours** (2 h 36 min) : nuits 1, 2 et 3 **adoptées d'affilée** (la course de 2 jours est
reproduite), nuits 4 et 5 rejetées pour **oubli des anciens faits**, malgré des révisions ×2, ×4, ×8.

| | Faits sus (reformulés) | Culture générale | Verdict |
|---|---|---|---|
| Nuit 1 | 5/6 | 0,82 | adoptée |
| Nuit 2 | 5/12 | 0,84 | adoptée |
| Nuit 3 | 7/18 | 0,87 | adoptée |
| Nuit 4 | 7/24 | 0,87 | rejetée |
| Nuit 5 | 7/30 | 0,87 | rejetée |
| *Naïf (v0.4), jour 5* | *5/30* | *0,45* | *—* |

Bilan : HYPNOS retient plus de faits que le naïf (7 contre 5 sur 30) **en conservant toute sa culture générale**
(0,87 contre 0,45). Limite mesurée : **saturation vers 18–24 faits** avec un budget fixe de 480 exemples. La
part des anciens faits (48 exemples pour 18 faits × ~7 exemples) ne suffit plus à les maintenir. Pistes :
budget croissant en racine du nombre de faits ; consolidation définitive (fusion dans le modèle de base)
des faits stables. Limites : un seul tirage ; généralisation partielle (7 faits sur 18 rappelés sur
paraphrased probes après la nuit 3).

**v1.1, 5 jours, sqrt budget** (`hypnos_sqrt`, 2 h 52 min) : **5 nuits sur 5 adoptées**.

| Nuit | Budget (exemples) | Faits sus (reformulés) | Culture générale | Essais |
|---|---|---|---|---|
| 1 | 480 | 5/6 | 0,86 | 1 |
| 2 | 679 | 9/12 | 0,85 | 2 |
| 3 | 831 | 11/18 | 0,85 | 1 |
| 4 | 960 | 16/24 | 0,84 | 2 |
| 5 | 1 073 | **23/30** | **0,89** | 2 |

Comparaison au jour 5, même protocole, 30 faits :

| Stratégie | Faits sus (reformulés) | Culture générale (origine 0,86) |
|---|---|---|
| Fine-tuning naïf (v0.4) | 5/30 | 0,45 |
| HYPNOS, budget fixe (v1.0.2) | 7/30 (saturation dès la nuit 4) | 0,87 |
| **HYPNOS, budget sqrt (v1.1)** | **23/30** | **0,89** |

Aucune question perdue avec un nom fictif sur les 5 nuits ; le remède « révision des anciens faits ×2 »
suffit à chaque fois. Le sqrt budget repousse la saturation observée avec un budget fixe
(18–24 faits). Limites : un seul tirage ; 30 faits ; un modèle de 1,5B ; notation lexicale.
Prochaines étapes : plusieurs tirages, plus de jours et de faits, ablations de chaque composant.

**v1.1.1, répétitions (seeds 1 et 2)** : seed 1 → 13/30, retention 0,85, night 4 rejetée (tiraillement
entre anciens faits et retention) ; seed 2 → 25/30, retention 0,83, 5/5 nights. Avec le run de la nuit
(seed 0 : 23/30, 0,89) : **20,3 ± 6,4 facts / 30, retention 0,86 ± 0,03, 14 nights accepted sur 15**.
La retention et l'accumulation des facts sont robustes ; le score final varie fortement d'un seed à l'autre.

**v1.2, past replay ×2 dès le premier essai** (`hypnos_sqrt_x2`, `past_repeat_start: 2`), testé sur le seed
le plus faible (seed 1) : **20/30 facts (vs 13), retention 0,87 (vs 0,85), 5/5 nights accepted, toutes au
premier essai, 2 h 20 (vs 3 h 11)**. Par night : 6/6 0,85 · 8/12 0,85 · 13/18 0,87 · 13/24 0,84 · 20/30 0,87.
La night 4, rejetée 3 fois en `hypnos_sqrt`, passe du premier coup : réviser davantage les anciens facts
dès le départ évite le tiraillement que la dosage devait corriger après coup, d'où aussi le gain de temps.
Seed 0 (`hypnos_sqrt_x2`, 3 h 02) : **25/30 facts (vs 23), retention 0,89 (identique), 5/5 nights accepted**.
Par night : 5/6 0,88 · 10/12 0,84 · 15/18 0,83 · 21/24 0,85 · 25/30 0,89. Nights 3, 4 et 5 : essai 1 rejected
pour perte des anciens facts, remède « past ×2 » (replay ×4), essai 2 accepted ; la retention remonte au lieu
de baisser. La dose reste bloquée à ×1,21 (le boost ne s'applique qu'après un succès au premier essai).
Conclusion provisoire : partir à ×2 aide, mais le besoin de révision grandit avec le nombre de facts
consolidés → piste : un past replay qui grandit avec ce nombre.
Seed 2 (`hypnos_sqrt_x2`, 2 h 23) : **18/30 facts (vs 25), retention 0,89 (vs 0,83), 5/5 nights, toutes au premier
essai**. Par night : 4/6 0,86 · 10/12 0,87 · 15/18 0,84 · 19/24 0,84 · 18/30 0,89. La night 5 (dose ×1,46) est
accepted alors que le score baisse : le past-memory check tolère 0,1 de recul et la retention remonte.
**Bilan x2 sur 3 seeds : 21,0 ± 3,6 facts / 30 (vs 20,3 ± 6,4), retention 0,88 ± 0,01 (vs 0,86 ± 0,03),
15/15 nights accepted (vs 14/15).** Conclusion honnête : x2 n'apprend pas plus en moyenne, mais il rend le système
**plus stable** (écart-type presque divisé par deux) et protège mieux la retention. Il devient la configuration
par défaut. Pistes : past replay qui grandit avec le nombre de facts ; limiter le boost de dose (×1,46 en night 5).

Deux bugs de mesure corrigés en route : la note d'apprentissage comptait les mots de la question, et
la drift était mesurée sur des anchors que le modèle venait de réviser.

## Architecture du code

| Fichier | Rôle |
|---|---|
| `hypnos/journal.py` | journal épisodique (JSONL), cible d'apprentissage de chaque souvenir |
| `hypnos/hippocampus.py` | score de priorité, sélection, déduplication |
| `hypnos/dreams.py` | 4 types de rêves et filtre de fidélité par termes-clés |
| `hypnos/replay.py` | mémoire longue par réservoir, anchors jamais évincées |
| `hypnos/guardian.py` | examen avant/après et verdict |
| `hypnos/cycle.py` | orchestration d'une nuit, état, rapports, retour en arrière |
| `hypnos/hf_backend.py` | vrai cerveau : transformers + PEFT (CUDA et ROCm) |
| `hypnos/backend.py` | interface du cerveau et cerveau factice |
| `experiments/run_nights.py` | comparaison des stratégies |

Pour brancher un autre moteur (llama.cpp, MLX, Unsloth…), il suffit d'implémenter les 4 méthodes
de `Backend` : `generate`, `nll`, `train`, `load_adapter`.

## Qui l'a déjà fait ? (état de l'art, novembre 2026)

Soyons honnêtes : **l'idée du « sommeil » pour les LLM n'est pas neuve, et elle est même très active
en 2026.**

| Travail | Ce qu'il fait | Différence avec HYPNOS |
|---|---|---|
| **Google Research, « Language Models Need Sleep »** (Behrouz, Hashemi, Mirrokni, arXiv 2606.03979, blog du 27/10/2026) | Phase de sommeil : consolidation par distillation dans des blocs MoE pré-alloués, puis « rêves » par RL | Architecture spéciale (MoE/« Hope »), moyens de labo, pas de code annoncé. HYPNOS : n'importe quel modèle HF + LoRA, sur un seul GPU |
| **Lee, McLeish, Goldstein, Fanti, « Do LMs Need Sleep? »** (arXiv 2605.26099, ICML/NeurIPS 2026) | Le sommeil transforme le contexte en *fast weights* SSM | Vise le long contexte, pas l'apprentissage au fil des jours |
| **SEAL** (MIT, arXiv 2506.10943) | Le modèle écrit ses propres données d'entraînement | Pas de mécanisme anti-oubli dans la v1 (les auteurs le disent) |
| **SA-SFT, « Talking to Yourself »** (arXiv 2602.20162) | Mélanger des auto-dialogues réduit l'oubli | C'est l'idée de nos *anchors* |
| **STABLE** (arXiv 2510.16089) | Gating des mises à jour LoRA par KL | Proche de notre *guardian* |
| **Discovery by Dreaming** (arXiv 2607.16256) | Rêves de recombinaison + LoRA sur Mac | Le plus proche en esprit et en matériel |
| Gal Lahat (Substack), « Sleeping LLM » (Zenodo), Active Dreaming Memory | Prototypes indépendants REM / rêves / MEMIT | Rapports courts, peu de comparaisons systématiques |

**Ce qu'HYPNOS apporte de plus :** aucune brique n'est inédite. L'intérêt est l'**assemblage**
(hippocampe + rêves filtrés + anchors + guardian qui peut rejeter une nuit et revenir en arrière),
le fait qu'il soit **ouvert et tourne sur du matériel grand public (AMD inclus)**, et surtout le
**banc d'ablations reproductible** sur des faits fictifs. Un résultat chiffré et honnête
(« sur un modèle 1,5B, les rêves apportent +X % de généralisation, le replay évite Y % d'oubli »)
est exactement ce qui manque à la plupart des prototypes indépendants.

## Limites connues

- Le filtre de fidélité des rêves est lexical (termes-clés). Un juge LLM ou par embeddings serait plus fin.
- Une suite de retention de 20 questions est un thermomètre grossier. Pour un résultat publiable,
  ajoutez des sous-ensembles de MMLU-fr, GSM8K, etc.
- Chaque nuit empile des mises à jour sur le même LoRA. Les fusions séquentielles (*Merge before
  Forget*, arXiv 2512.23017) ou un LoRA par période sont des pistes d'amélioration.
- Pour 30 souvenirs par nuit et un modèle de 1,5B, comptez quelques minutes à quelques dizaines de
  minutes selon le GPU. C'est à mesurer.

**v1.3, passage sous WSL2** (Ubuntu 24.04, ROCm 7.2.1 via librocdxg, PyTorch 2.9.1, mêmes seuils de guardian que
Windows) : seed 0 `hypnos_sqrt_x2` → **24/30 facts, retention 0,87, 5/5 nights, 2 h 21** (Windows : 25/30, 0,89,
3 h 02). Résultats équivalents, environ **23 % plus rapide** à code identique. La calibration WSL donne un noise floor
plus bas (tolérance 0,01 au lieu de 0,04) ; pour comparer à conditions égales, les seuils Windows ont été gardés.
Ensuite : **batched generation** (examens, dreams, anchors, template anchors et NLL traités par lots de 16).
Vérification avant run : `experiments/check_batch.py` (mêmes réponses ? combien plus rapide ?).
Vérification `check_batch.py` (100 questions, modèle d'origine, lots de 16 triés par longueur) : génération **×5,6 plus
rapide** (104,6 s → 18,8 s), 70/100 réponses identiques mot pour mot, 2 bascules juste→faux (86 → 84, biais −2,
indiscernable du hasard sur 100 questions). Les écarts viennent surtout de l'ordre des calculs du GPU en lot, pas du
padding. Sans effet sur le guardian, qui mesure avant et après de la même façon. La NLL par lots s'est révélée plus
LENTE (3,0 s → 6,6 s) : elle reste une par une (`batch_nll: false`).
Run complet WSL + batched generation (seed 0, `hypnos_sqrt_x2`) : **22/30 facts, retention 0,85 (= origine), 5/5 nights,
1 h 11** (WSL sans lots : 24/30, 0,87, 2 h 21 ; Windows : 25/30, 0,89, 3 h 02). Par night : 4/6 0,85 · 10/12 0,86 ·
13/18 0,82 · 17/24 0,87 (2 essais) · 22/30 0,85 (2 essais). Vitesse ×2 par rapport à WSL sans lots, ×2,6 par rapport à
Windows ; un retry ne coûte plus qu'environ 5 min. Score un peu plus bas (−2 à −3 facts) : dans l'écart entre seeds
(±3,6), mais à surveiller, car le check avait aussi montré un biais de −2 sur la culture générale. Les runs suivants
(dont le run longue durée de 20 nights) sont en batched : ils diront si l'écart se confirme.

**v1.4 — le plafond des 20 nuits** (1,5B, 120 faits, seed 0, 29-30/11). Nuits 1-5 **identiques au bit près** au run
de 5 nuits (reproductibilité). Puis : 23/36 · 23/42 · **28/48 (0,81, meilleur cerveau)**, et les nuits 9, 10, 11
**rejetées** (3 essais chacune) → arrêt anticipé. Le 3e essai s'effondre de plus en plus : 16 → 20 → **33 questions
perdues**, jusqu'à 25 réponses contaminées par des noms fictifs ; la dose fond (×0,93 → ×0,65 → ×0,46).

Diagnostic, chiffres à l'appui :
1. **Bug : la révision des anciens faits mangeait les ancres.** Dans `_budget_batch`, les ancres recevaient « le
   reste » du budget. Révision ×2 → ancres à 65 % ; ×4 → 45 % ; **×8 (3e essai) → 5 %** au lieu de 75 %. Le modèle
   n'avait presque plus rien pour tenir sa culture générale : c'est l'effondrement et la contamination.
2. **Dilution** : le budget grandit en √n mais la part « faits » est fixe, donc chaque ancien fait est vu de moins
   en moins (~20 exemples à 6 faits, ~7 à 48, ~4,5 à 120).
3. **Dose qui fond** : les réductions d'une nuit ratée étaient reportées sur les suivantes.
4. Possible biais de mesure (faits 31-120 plus difficiles) : non vérifiable sans détail par fait.

Corrections (stratégie `hypnos_v14`, l'ancienne reste disponible pour comparer) : ancres **protégées** (jamais sous
leur part normale) ; révision plafonnée à **×4**, au-delà **plus d'exemples par ancien fait** (×1,5) ; plancher de
**6 exemples par ancien fait** ; une nuit rejetée **ne baisse plus** la dose des suivantes ; remède
**anti-contamination** (≥ 3 questions perdues avec un nom fictif → plus d'ancres de même gabarit). Nouveau :
`facts_detail.csv` (résultat fait par fait, nuit par nuit), évaluation par lots, et `experiments/analyze_facts.py`
(rappel par cohorte, faits jamais retenus, faits appris puis perdus) pour trancher le point 4.


## v1.4 — résultat du run 20 nights (1.5B, seed 0, 120 facts) — 30/11

`hypnos_v14` : **20/20 nights adoptées (17 du premier coup), ~77/120 facts, retention 0,87** (origine 0,89), 4 h 21.
L'ancien run (v1.3) plafonnait à 28/48 (night 8) puis s'effondrait aux nights 9-11 : le bug des ancres rognées
était bien la cause. Dose plafonnée à ×1,50 dès la night 12, sans dégât.

Rappel par cohorte (`analyze_facts.py`) : les facts des jours 1-5 oscillent entre 12 et 21/30 de la night 6 à la
night 20 ; les autres cohortes se stabilisent vers 19-23/30. Ce n'est pas un oubli qui s'accumule : ça oscille.

## v1.4.1 — le score était trop sévère, et les vraies erreurs sont des CONFUSIONS — 30/11

En lisant les réponses « fausses » : beaucoup sont JUSTES. « Le plus haut mont du Valdorie est le mont Keldra, à
4 212 mètres » comptait faux (haut ≠ haute), comme « l'église en bois de Torsvåg, datant de 1150 » (l'église ≠
église) ou « Lumetrix a son siège à Brennhaven ». `answer_recall ≥ 0,8` exige 80 % des mots de la correction.

Nouveau score `hypnos.text.fact_hit` : la réponse doit contenir les CLÉS de la correction (noms propres et
nombres absents de la question, racinisés, élisions retirées, milliers recollés), tout nombre doit être exact,
et une réponse qui récite un AUTRE fait (« Le fleuve Isarne traverse Brennhaven » à « quelle est la capitale ? »)
est fausse. Les noms partagés par ≥ 3 facts (Brennhaven, Kessvik, Saltmere, Keldra) ne comptent que s'ils
sont la seule clé. L'ancien score reste écrit (`hit`, `learning`) pour comparer avec les anciens runs ; le
nouveau est à côté (`hit_keys`, `learning_keys`). `experiments/rescore_facts.py` re-note un run existant.

Les vraies erreurs restantes sont surtout des **confusions entre souvenirs** : à « quelle est la capitale ? »
le modèle répond « la deuxième ville est Kessvik » ; au glacier, le volcan ; au massif, le glacier ; à
l'aéroport, le partenaire commercial. Le fait est su, mais attaché à la mauvaise question : interférence entre
faits de même gabarit (« Le plus X de Valdorie est Y »). Piste v1.5 : des rêves CONTRASTIFS (« la capitale est
Brennhaven — Kessvik est la deuxième ville ») entre faits voisins.

Défaut du jeu de données (de ma faute, faits 31-120) : « langue officielle » a deux versions (jour 2 : le
valdorien, langue balte ; jour 13 : valdorien + sami du Nord), et « Keldra » sert à la fois de mont, de massif,
de fleur et d'oiseau. À corriger dans une v2 du fichier, pas en cours de comparaison.

## v1.5 — rêves contrastifs (préparée le 01/12, à tester)

Une seule nouveauté par rapport à `hypnos_v14` : la stratégie `hypnos_v15` ajoute des **paires contrastives**
(`hypnos/contrast.py`). Chaque nuit, on forme des paires de souvenirs voisins :
1. confusions OBSERVÉES : avant d'entraîner, le gardien interroge déjà le cerveau actuel sur chaque souvenir
   consolidé ; si la réponse récite un autre souvenir, la paire est formée (questions d'entraînement
   seulement, jamais les questions d'évaluation) ;
2. voisins STATIQUES : pour chaque souvenir, celui dont la question lui ressemble le plus (~100 paires à 120 faits).

Deux exemples par paire, écrits sans génération : les deux questions ensemble (chaque réponse à sa place), et la
mauvaise réponse proposée puis corrigée (« Non. La capitale est Brennhaven. En revanche, la deuxième ville est
Kessvik. »). Budget inchangé : 20 % de la révision des anciens faits devient des paires ; les ancres ne bougent pas.

Risque connu : le 2e exemple fait écrire la réponse de B après la question de A. S'il augmente les confusions, on
le retirera et on gardera seulement le premier.

Critère de succès (1.5B, seed 0, 120 facts, score par clés) : confusions < 15 (v1.4 : 26), facts ≥ 88, rétention
≥ 0,86, aucune night rejetée de plus.

## v1.5 — résultat : les rêves contrastifs AGGRAVENT les confusions (03/12)

Même setup que la v1.4 1.5B (seed 0, 120 facts, mêmes seuils). Score par clés, night 20 :

| | v1.4 | v1.5 |
|---|---|---|
| Facts | 88/120 | 85/120 |
| Rétention | 0,87 | 0,88 |
| Réponses fausses | 32 | 35 |
| dont confusions | 26 | **30** |
| Nights à 2 essais | 3 | 6 |

Résultat négatif, et instructif. Les confusions visées restent (la capitale répond toujours « Kessvik »), et de
NOUVELLES apparaissent exactement entre les voisins statiques que la v1.5 a appariés : le point culminant répond
avec la tour Ravnstad (plus haut bâtiment), Kessvik devient la réponse à la cheffe du gouvernement. Les confusions
observées pendant la nuit, sur les questions d'ENTRAÎNEMENT, montent aussi en fin de run (14 → 20).

Lecture : les deux formats mettent la question de A et la réponse de B dans la MÊME séquence d'entraînement. Le
modèle apprend leur co-occurrence, pas leur différence : l'exemple « Est-ce : B ? → Non. A. En revanche, B »
renforce le lien A → B qu'il devait casser. En plus, prendre 20 % de la révision des anciens faits fait décrocher
des souvenirs (6 nights à 2 essais au lieu de 3).

Décision : `hypnos_v14` reste la référence. `hypnos_v15` reste dans le code pour la reproductibilité, documentée
comme échec. Pistes, une à la fois : (1) plus de questions DIFFÉRENTES par fait (rêves de type « question ») au
lieu de paires ; (2) moins de révision pour les faits déjà maîtrisés, pour que les « aimants » (capitale,
deuxième ville) ne deviennent pas la réponse par défaut ; (3) plus de seeds sur la v1.4 avant toute publication.

## v1.6 — corrections qui se contredisent (préparée le 03/12, à tester)

Question d'un lecteur (Mohssine Serraji, LinkedIn) : « L'agent corrige une procédure lundi, elle change encore
trois semaines plus tard : le modèle garde la dernière version, ou un mélange des deux ? ». Réponse honnête :
jusqu'ici HYPNOS ne gère pas ça (les deux versions sont révisées chaque nuit ; déjà vu avec les deux faits
contradictoires sur la langue officielle).

Remède, une seule nouveauté (`hypnos_v14_maj`) : une correction étiquetée `topic:<sujet>` REMPLACE les anciennes du
même sujet. Les anciens épisodes sortent du journal actif, leurs souvenirs (épisode, rêves, révisions) sortent de la
mémoire longue. Comme le LoRA est reconstruit depuis l'origine chaque nuit, l'ancienne version n'est plus entraînée
du tout dès la nuit suivante. Ce que la v1.6 ne fait pas encore : DÉTECTER seule que deux corrections parlent de la
même chose (ici l'étiquette est donnée, comme une fiche datée avec son responsable dans un RAG).

Banc d'essai `data/monde_fictif_maj.jsonl` : 12 jours, 6 corrections par jour, dont 8 MISES À JOUR aux jours 5 à 8
(2 par jour) de faits appris aux jours 1 à 4 : chef du gouvernement, effectif et siège de Lumetrix, population,
monnaie, aéroport, fête nationale, produit phare. Chaque version a ses mots-clés (`keys`). Chaque nuit, pour chaque
sujet mis à jour : le modèle répond-il la nouvelle version, l'ancienne, un mélange, ou rien ? (`versions.csv`).

Protocole : `hypnos_v14` (sans remplacement) contre `hypnos_v14_maj`, même seed, même modèle, même run.

## v1.6 — résultat : le remplacement efface l'ancienne version (03/12)

1.5B, seed 0, `data/monde_fictif_maj.jsonl` (12 nuits, 8 sujets mis à jour aux nuits 5 à 8). Les deux stratégies
tournent l'une après l'autre dans le même programme : elles ne partent pas du même état aléatoire (nuit 1 : 0,50
contre 0,83 alors que rien ne diffère encore), ce qui donne une idée du bruit.

Réponses aux 8 sujets mis à jour, nuits 8 à 12 (40 réponses par stratégie) :

| | sans remplacement (`hypnos_v14`) | avec remplacement (`hypnos_v14_maj`) |
|---|---|---|
| nouvelle version | 17 | **24** |
| ANCIENNE version | **20** | **0** |
| mélange | 0 | 0 |
| ni l'une ni l'autre | 3 | 16 |

Sans remplacement, le modèle ne mélange jamais les deux versions dans une réponse, mais il OSCILLE d'une nuit à
l'autre (nuit 8 : 7 anciennes sur 8 ; nuit 12 : 6 nouvelles sur 8). Avec remplacement, l'ancienne version n'apparaît
plus jamais, dès la nuit de la mise à jour. Apprentissage final identique (0,66 ; clés 0,78), rétention 0,87 contre
0,88, aucune nuit rejetée.

Limite : avec remplacement, 3 sujets sur 8 ne reçoivent ni l'ancienne ni la nouvelle réponse à la fin. L'ancienne
est bien effacée, la nouvelle pas encore ancrée. Piste : plus de révision pour une mise à jour récente. Autres
limites : un seul run, 8 sujets, et l'étiquette « même sujet » est donnée à la main (détection automatique à faire).

## v1.7 — le gardien COMPTE les confusions (préparée le 04/12, à tester)

Idée de Mohssine Serraji (LinkedIn), après le résultat de la v1.6 : ne pas ENTRAÎNER sur des paires de faits
voisins (la v1.5 a montré que ça aggrave), mais s'en servir pour MESURER. Chaque nuit, le gardien interroge déjà le
cerveau sur tous les souvenirs consolidés (questions d'entraînement, jamais celles de l'évaluation). La v1.7 compte,
avant et après l'entraînement, combien de réponses sont fausses ET récitent un AUTRE souvenir
(`hypnos.contrast.count_confusions`), et écrit le détail dans `reports/night_XXXX_tN_confusions.json`.

- `hypnos_v17` : suivi seulement. L'apprentissage est celui de la v1.4 ; on gagne une courbe des confusions nuit
  par nuit, à comparer au décompte final sur les questions reformulées (`rescore_facts.py`).
- `hypnos_v17_strict` : la nuit est refusée si les confusions montent de 3 ou plus ; remède : dose plus douce.

Critère : `hypnos_v17_strict` doit finir avec moins de confusions que la v1.4 (26 sur les questions reformulées)
sans perdre de faits (88) ni de culture générale (0,87).
