from __future__ import annotations

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from surrogate.dataset import load_dataset
from surrogate.train import train_fno
from telemetry.logger import JsonlLogger, get_git_commit


def load_config(path: str) -> dict:
    with open(path) as f:
        return json.load(f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.json")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--model-dir", default="models")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--out", default="logs/train.jsonl")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.epochs is not None:
        cfg["surrogate"]["epochs"] = args.epochs

    train_data = load_dataset(os.path.join(args.data_dir, "train.npz"))
    val_data = load_dataset(os.path.join(args.data_dir, "val.npz"))

    result = train_fno(train_data, val_data, cfg, model_dir=args.model_dir, seed=cfg["project"]["seed"])
    summ = result["summary"]

    logger = JsonlLogger(args.out)
    record = {
        "commit": get_git_commit(ROOT),
        "seed": cfg["project"]["seed"],
        "option": "A",
        "mode": "surrogate_train",
        "wall_clock_s": summ["wall_clock_s"],
        "rss_peak_mb": summ["rss_peak_mb"],
        "vram_peak_mb": None,
        "p95_step_ms": summ["p95_step_ms"],
        "p99_step_ms": summ["p99_step_ms"],
        "one_percent_low_ms": summ["one_percent_low_ms"],
        "l2_error": None,
        "conservation_residual": None,
        "notes": f"epochs={cfg['surrogate']['epochs']},n_params={summ['n_params']},best_val={summ['best_val']:.6f}",
        "n_params": summ["n_params"],
        "best_val": summ["best_val"],
    }
    logger.log(record)
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
