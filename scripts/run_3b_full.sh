#!/usr/bin/env bash
# Run complet du 3B : calibration -> mêmes seuils que le 1,5B -> 5 nights (seed 0).
# Usage (depuis ~/hypnos, .venv activé) :  bash scripts/run_3b_full.sh
set -euo pipefail
export TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1
SEED="${1:-0}"

echo "=== 1/3 Calibration du 3B ==="
python experiments/calibrate.py -c configs/rx7700xt_3b.yaml \
  --out runs/calibration_3b.json --cache runs/anchors_cache_3b.json

echo "=== 2/3 Même tolérance de perte que le 1,5B (0,04) ; NLL et dérive : celles calibrées pour le 3B ==="
python - <<'PY'
import json
p = "runs/calibration_3b.json"
d = json.load(open(p))
print("plancher 3B mesuré :", d["recommended"])
# La NLL dépend du modèle : on garde le seuil NLL calibré pour le 3B. Seule la tolérance de
# questions perdues (comparable entre modèles) est alignée sur les runs du 1,5B.
d["recommended"].update(max_retention_drop=0.04, max_drift=0.15)
json.dump(d, open(p, "w"), indent=2)
print("seuils appliqués   :", d["recommended"])
PY

echo "=== 3/3 Run de 5 nights (seed ${SEED}) ==="
python experiments/run_nights.py -c configs/rx7700xt_3b.yaml --fresh \
  --out "runs/3b_x2_seed${SEED}" --strategies hypnos_sqrt_x2 --seed "${SEED}" \
  --cache runs/anchors_cache_3b.json 2>&1 | tee "runs/3b_seed${SEED}.log"
