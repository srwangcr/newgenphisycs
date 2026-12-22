from __future__ import annotations

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from surrogate.dataset import generate_dataset, save_dataset


def load_config(path: str) -> dict:
    with open(path) as f:
        return json.load(f)


def base_cfg_from(cfg: dict) -> dict:
    d = {}
    d.update(cfg["domain"])
    d.update(cfg["physics"])
    d.update(cfg["time"])
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.json")
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    out_dir = args.out_dir or cfg["paths"]["data_dir"]
    base = base_cfg_from(cfg)
    scfg = cfg["surrogate"]
    seed = cfg["project"]["seed"]
    window = scfg["pair_window"]
    pairs = scfg["pairs_per_case"]
    max_steps = scfg.get("max_train_steps_per_sample")

    os.makedirs(out_dir, exist_ok=True)

    splits = [
        ("train", scfg["train_cases"], seed, False),
        ("val", scfg["val_cases"], seed + 1, False),
        ("test_id", scfg["test_id_cases"], seed + 2, False),
        ("test_ood", scfg["ood_cases"], seed + 3, True),
    ]
    for name, cases, s, ood in splits:
        print(f"[data] generating {name} ({cases} cases, {pairs} pairs/case)...", flush=True)
        data = generate_dataset(base, cases, window, seed=s, ood=ood,
                                pairs_per_case=pairs, max_train_steps_per_sample=max_steps)
        save_dataset(os.path.join(out_dir, f"{name}.npz"), data, {"split": name, "seed": s})
        p = os.path.join(out_dir, f"{name}.npz")
        print(f"  {name}.npz: {data['T_in'].shape[0]} pairs, {os.path.getsize(p)/1024/1024:.2f} MB")


if __name__ == "__main__":
    main()
