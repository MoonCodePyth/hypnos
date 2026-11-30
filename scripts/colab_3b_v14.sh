#!/usr/bin/env bash
# Colab (CUDA) : calibration du 3B sur CE matériel -> seuils alignés -> 20 nights v1.4, 120 facts.
# Usage : bash scripts/colab_3b_v14.sh [seed]
set -euo pipefail
SEED="${1:-0}"
OUT="runs/colab_3b_v14_seed${SEED}"

if [ ! -f runs/calibration_colab_3b.json ]; then
  echo "=== 1/3 Calibration du 3B sur ce GPU ==="
  python experiments/calibrate.py -c configs/colab_3b.yaml \
    --out runs/calibration_colab_3b.json --cache runs/anchors_cache_colab_3b.json
  echo "=== 2/3 Seuils : perte 0,04 et dérive 0,15 comme partout ; NLL = celle calibrée ici ==="
  python - <<'PY'
import json
p = "runs/calibration_colab_3b.json"
d = json.load(open(p))
print("plancher mesuré :", d["recommended"])
d["recommended"].update(max_retention_drop=0.04, max_drift=0.15)
json.dump(d, open(p, "w"), indent=2)
print("seuils appliqués :", d["recommended"])
PY
else
  echo "=== Calibration déjà faite : runs/calibration_colab_3b.json ==="
fi

echo "=== 3/3 20 nights v1.4 (seed ${SEED}) ==="
python experiments/run_nights.py -c configs/colab_3b.yaml --fresh --out "$OUT" \
  --strategies hypnos_v14 --seed "$SEED" --facts data/monde_fictif_120.jsonl --days 20 \
  --cache runs/anchors_cache_colab_3b.json 2>&1 | tee "${OUT}.log"
