"""Train the DINOv2-feature verifier on the RDD2022 tiles (panodamage/deep_verifier.py).

    python scripts/train_deep_verifier.py --dataset data/rdd2022_8k --out models/rdd2022_dino_verifier.joblib
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import json
import logging

from panodamage.config import load_config
from panodamage.deep_verifier import train_deep_verifier

ap = argparse.ArgumentParser()
ap.add_argument("-c", "--config", default="configs/rdd2022.yaml")
ap.add_argument("--dataset", required=True, help="tile dataset from 'prepare-rdd' (images/, labels/ train + val)")
ap.add_argument("--out", default="models/rdd2022_dino_verifier.joblib")
ap.add_argument("--backbone", default="facebook/dinov2-base")
ap.add_argument("--kinds", nargs="+", default=["logreg", "hgb"])
ap.add_argument("--max-tiles", type=int)
ap.add_argument("--device", default="cuda")
a = ap.parse_args()
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
r = train_deep_verifier(load_config(a.config), a.dataset, a.out, a.backbone, a.kinds, max_tiles=a.max_tiles, device=a.device)
print(json.dumps({"classifier": r["classifier"], "train_samples": r["train_samples"],
                  **{k: round(v["macro_f1"], 4) for k, v in r["candidates"].items()}}, indent=1))
