from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Dict, List

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from baseline.stefan_2d import StefanConfig, run_baseline, energy_residual, l2_relative_error, liquid_fraction
from surrogate.dataset import load_dataset, make_config, sample_case_params, generate_pair
from surrogate.train import load_model
from surrogate.predict import rollout_surrogate, predict_next
from telemetry.logger import TelemetryTracker, JsonlLogger, get_git_commit, check_memory_or_fail


def load_config(path: str) -> dict:
    with open(path) as f:
        return json.load(f)


def base_cfg_from(cfg: dict) -> dict:
    d = {}
    d.update(cfg["domain"])
    d.update(cfg["physics"])
    d.update(cfg["time"])
    d.pop("dx", None)
    d.pop("dy", None)
    return d


def make_scfg(cfg: dict, overrides: dict = None) -> StefanConfig:
    base = base_cfg_from(cfg)
    if overrides:
        base.update(overrides)
    allowed = {f.name for f in StefanConfig.__dataclass_fields__.values()}
    return StefanConfig(**{k: v for k, v in base.items() if k in allowed})


def percentile(vals, p):
    if len(vals) == 0:
        return 0.0
    s = sorted(vals)
    k = (len(s) - 1) * p / 100.0
    f = int(k)
    c = min(f + 1, len(s) - 1)
    return s[f] + (k - f) * (s[c] - s[f])


def summarize_step_times(step_times_s: List[float], wall_clock_s: float, rss_peak_mb: float) -> Dict:
    ms = [s * 1000 for s in step_times_s]
    n = max(1, int(len(ms) * 0.01))
    worst = sorted(ms, reverse=True)[:n]
    return {
        "wall_clock_s": wall_clock_s,
        "rss_peak_mb": rss_peak_mb,
        "p95_step_ms": percentile(ms, 95),
        "p99_step_ms": percentile(ms, 99),
        "one_percent_low_ms": sum(worst) / len(worst) if worst else 0.0,
        "n_steps": len(ms),
    }


def eval_dataset(model, data: Dict[str, np.ndarray], cfg: dict, device: str = "cpu") -> Dict:
    T_in = data["T_in"]
    T_out = data["T_out"]
    phi_in = data["phi_in"]
    phys = cfg["physics"]
    errors = []
    cons = []
    for i in range(len(T_in)):
        pred = predict_next(model, T_in[i], phi_in[i], phys, device=device)
        ref = T_out[i]
        errors.append(l2_relative_error(pred, ref))
        # conservation-ish sanity on predicted field: energy drift relative to input
        e_in = float(np.sum(T_in[i]))
        e_out = float(np.sum(pred))
        denom = max(abs(e_in), 1e-12)
        cons.append(abs(e_out - e_in) / denom)
    return {
        "l2_mean": float(np.mean(errors)),
        "l2_max": float(np.max(errors)),
        "l2_p95": float(np.percentile(errors, 95)),
        "conservation_mean": float(np.mean(cons)),
        "conservation_max": float(np.max(cons)),
        "n": len(errors),
    }


def benchmark_pair(model, cfg: dict, device: str = "cpu", n_rollout: int = 20) -> Dict:
    """Benchmark baseline vs surrogate on same case and same rollout horizon."""
    scfg = make_scfg(cfg)
    # Build a reference case (deterministic)
    from baseline.stefan_2d import initial_conditions
    T0, H0, phi0, _ = initial_conditions(scfg)

    # Baseline: run exactly n_rollout*save_every steps
    max_steps = n_rollout * cfg["time"]["save_every"]
    tracker_b = TelemetryTracker(sample_interval_s=0.05)
    tracker_b.start()
    t0 = time.perf_counter()
    base_res = run_baseline(scfg, record_every=cfg["time"]["save_every"], max_steps=max_steps)
    wall_b = time.perf_counter() - t0
    tracker_b.stop()
    for s in base_res["step_times_s"]:
        tracker_b.record_step(float(s))
    summ_b = summarize_step_times(list(base_res["step_times_s"]), wall_b, tracker_b.rss_peak_mb)
    summ_b["conservation_residual"] = energy_residual(base_res, scfg)

    # Surrogate: autoregressive rollout of n_rollout predictions (each = one save_every window)
    tracker_s = TelemetryTracker(sample_interval_s=0.05)
    tracker_s.start()
    t0 = time.perf_counter()
    sur_res = rollout_surrogate(model, T0, cfg, n_steps=n_rollout, device=device)
    wall_s = time.perf_counter() - t0
    tracker_s.stop()
    for s in sur_res["step_times_s"]:
        tracker_s.record_step(float(s))
    summ_s = summarize_step_times(list(sur_res["step_times_s"]), wall_s, tracker_s.rss_peak_mb)

    # Compare final states (same horizon)
    # baseline snapshots: index 0 is initial, then after each save_every. We want after n_rollout windows.
    T_base_final = base_res["T"][-1]
    T_sur_final = sur_res["T"][-1]
    l2 = l2_relative_error(T_sur_final, T_base_final)

    # surrogate conservation residual on its own rollout (energy drift relative to initial)
    e0 = float(np.sum(sur_res["T"][0]))
    eN = float(np.sum(sur_res["T"][-1]))
    cons_sur = abs(eN - e0) / max(abs(e0), 1e-12)

    return {
        "baseline": summ_b,
        "surrogate": summ_s,
        "speedup": summ_b["wall_clock_s"] / max(summ_s["wall_clock_s"], 1e-9),
        "l2_final": l2,
        "surrogate_conservation_residual": cons_sur,
        "baseline_conservation_residual": summ_b["conservation_residual"],
        "n_rollout": n_rollout,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.json")
    ap.add_argument("--model", default="models/fno2d_best.pt")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--out", default="logs/eval.jsonl")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    cfg = load_config(args.config)
    model = load_model(args.model, device=args.device)
    logger = JsonlLogger(args.out)
    commit = get_git_commit(ROOT)

    # ID eval
    test_id = load_dataset(os.path.join(args.data_dir, "test_id.npz"))
    id_metrics = eval_dataset(model, test_id, cfg, device=args.device)
    print("[eval] ID:", json.dumps(id_metrics))

    # OOD eval
    test_ood = load_dataset(os.path.join(args.data_dir, "test_ood.npz"))
    ood_metrics = eval_dataset(model, test_ood, cfg, device=args.device)
    print("[eval] OOD:", json.dumps(ood_metrics))

    # Benchmark
    bench = benchmark_pair(model, cfg, device=args.device, n_rollout=cfg["benchmark"]["rollout_windows"])
    print("[eval] Benchmark:", json.dumps(bench, indent=2))

    record = {
        "commit": commit,
        "seed": cfg["project"]["seed"],
        "option": "A",
        "mode": "surrogate_eval",
        "wall_clock_s": bench["surrogate"]["wall_clock_s"],
        "rss_peak_mb": bench["surrogate"]["rss_peak_mb"],
        "vram_peak_mb": None,
        "p95_step_ms": bench["surrogate"]["p95_step_ms"],
        "p99_step_ms": bench["surrogate"]["p99_step_ms"],
        "one_percent_low_ms": bench["surrogate"]["one_percent_low_ms"],
        "l2_error": bench["l2_final"],
        "conservation_residual": bench["surrogate_conservation_residual"],
        "notes": f"speedup={bench['speedup']:.2f}x, id_l2={id_metrics['l2_mean']:.4f}, ood_l2={ood_metrics['l2_mean']:.4f}",
        "id_metrics": id_metrics,
        "ood_metrics": ood_metrics,
        "benchmark": bench,
    }
    logger.log(record)
    print(f"[eval] logged to {args.out}")


if __name__ == "__main__":
    main()
