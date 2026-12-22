from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from baseline.stefan_2d import StefanConfig, run_baseline, energy_residual
from telemetry.logger import TelemetryTracker, JsonlLogger, get_git_commit, check_memory_or_fail


def load_config(path: str) -> dict:
    with open(path) as f:
        return json.load(f)


def make_cfg(cfg: dict) -> StefanConfig:
    d = cfg["domain"]
    p = cfg["physics"]
    t = cfg["time"]
    return StefanConfig(
        nx=d["nx"], ny=d["ny"], lx=d["lx"], ly=d["ly"],
        k_solid=p["k_solid"], k_liquid=p["k_liquid"],
        rho=p["rho"], cp_solid=p["cp_solid"], cp_liquid=p["cp_liquid"],
        latent_heat=p["latent_heat"], t_solidus=p["t_solidus"], t_liquidus=p["t_liquidus"],
        t_left_hot=p["t_left_hot"], t_right_cold=p["t_right_cold"], t_init_cold=p["t_init_cold"],
        initial_interface_x=p["initial_interface_x"],
        dt=t["dt"], nt=t["nt"], save_every=t["save_every"],
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.json")
    ap.add_argument("--out", default="logs/baseline.jsonl")
    ap.add_argument("--max-steps", type=int, default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    scfg = make_cfg(cfg)
    logger = JsonlLogger(args.out)
    tracker = TelemetryTracker()
    tracker.start()
    check_memory_or_fail()

    # run
    import time
    t0 = time.perf_counter()
    # wrap to capture per-step-ish telemetry via record_every blocks
    result = run_baseline(scfg, max_steps=args.max_steps)
    wall = time.perf_counter() - t0
    tracker.stop()

    # feed step times
    for s in result["step_times_s"]:
        tracker.record_step(float(s))

    res = energy_residual(result, scfg)
    summ = tracker.summary()
    # override wall clock with end-to-end
    summ["wall_clock_s"] = wall
    summ["rss_peak_mb"] = max(summ["rss_peak_mb"], tracker.rss_peak_mb)

    record = {
        "commit": get_git_commit(ROOT),
        "seed": cfg["project"]["seed"],
        "option": "A",
        "mode": "baseline",
        "wall_clock_s": summ["wall_clock_s"],
        "rss_peak_mb": summ["rss_peak_mb"],
        "vram_peak_mb": None,
        "p95_step_ms": summ["p95_step_ms"],
        "p99_step_ms": summ["p99_step_ms"],
        "one_percent_low_ms": summ["one_percent_low_ms"],
        "l2_error": None,
        "conservation_residual": res,
        "notes": f"nx={scfg.nx},ny={scfg.ny},nt={scfg.nt},dt={scfg.dt}",
        "n_steps": int(len(result["step_times_s"])),
    }
    logger.log(record)
    print(json.dumps(record, indent=2))

    os.makedirs(cfg["paths"]["data_dir"], exist_ok=True)
    np.savez_compressed(os.path.join(cfg["paths"]["data_dir"], "baseline_result.npz"),
                        **{k: v for k, v in result.items()})
    print(f"Saved baseline result and log to {args.out}")


if __name__ == "__main__":
    main()
