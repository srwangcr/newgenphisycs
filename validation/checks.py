"""Suite de validación separada: OOD + conservación + sanidad física del contrato A.

Uso:
    .venv/bin/python validation/checks.py --config configs/default.json --model models/fno2d_best.pt
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from baseline.stefan_2d import (
    StefanConfig, initial_conditions, run_baseline, energy_residual,
    enthalpy_balance_residual, l2_relative_error,
)
from surrogate.dataset import load_dataset
from surrogate.train import load_model
from surrogate.predict import predict_next, rollout_surrogate
from telemetry.logger import get_git_commit


def load_config(path: str) -> dict:
    with open(path) as f:
        return json.load(f)


def make_scfg(cfg: dict) -> StefanConfig:
    base = {}
    base.update(cfg["domain"])
    base.update(cfg["physics"])
    base.update(cfg["time"])
    allowed = {f.name for f in StefanConfig.__dataclass_fields__.values()}
    return StefanConfig(**{k: v for k, v in base.items() if k in allowed})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.json")
    ap.add_argument("--model", default="models/fno2d_best.pt")
    ap.add_argument("--out", default="reports/validation_report.json")
    args = ap.parse_args()

    cfg = load_config(args.config)
    model = load_model(args.model, device="cpu")
    scfg = make_scfg(cfg)
    phys = cfg["physics"]
    data_dir = cfg["paths"]["data_dir"]

    checks = {}

    # 1) Conservación del baseline (balance E vs flujo de frontera)
    bres = run_baseline(scfg, record_every=cfg["time"]["save_every"])
    res = energy_residual(bres, scfg)
    checks["baseline_conservation_residual"] = {"value": res, "pass": bool(res < 1e-6)}

    # 2) Error L2 ID y OOD en pares de un paso
    for split in ("test_id", "test_ood"):
        data = load_dataset(os.path.join(data_dir, f"{split}.npz"))
        errs = []
        for i in range(len(data["T_in"])):
            pred = predict_next(model, data["T_in"][i], data["phi_in"][i], phys, device="cpu")
            errs.append(l2_relative_error(pred, data["T_out"][i]))
        checks[f"{split}_l2_mean"] = {"value": float(np.mean(errs)), "max": float(np.max(errs))}
    checks["ood_no_blowup"] = {
        "pass": bool(checks["test_ood_l2_mean"]["value"] <= 0.20 and checks["test_ood_l2_mean"]["max"] <= 0.50)
    }

    # 3) Rollout autorregresivo: finitud, cotas y deriva energética
    T0, _, _, _ = initial_conditions(scfg)
    sres = rollout_surrogate(model, T0, cfg, n_steps=cfg["benchmark"]["rollout_windows"], device="cpu")
    Tf = sres["T"][-1]
    dt_window = scfg.dt * scfg.save_every
    cons_s = enthalpy_balance_residual(sres["T"], scfg, dt_window)
    cons_b = enthalpy_balance_residual(bres["T"], scfg, dt_window)
    checks["surrogate_rollout"] = {
        "finite": bool(np.isfinite(Tf).all()),
        "tmin": float(np.min(Tf)), "tmax": float(np.max(Tf)),
        "phi_in_bounds": bool(sres["phi"][-1].min() >= -1e-6 and sres["phi"][-1].max() <= 1.0 + 1e-6),
        "conservation_residual": cons_s,
        "baseline_conservation_residual": cons_b,
        "conservation_metric": "enthalpy_balance_residual (idéntico para ambos)",
        "pass": bool(np.isfinite(Tf).all() and cons_s < 0.25),
    }

    out = {"commit": get_git_commit(ROOT), "seed": cfg["project"]["seed"], "option": "A", "checks": checks}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
