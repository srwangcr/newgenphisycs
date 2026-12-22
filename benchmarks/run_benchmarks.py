from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from baseline.stefan_2d import (
    StefanConfig, run_baseline, energy_residual, enthalpy_balance_residual, l2_relative_error,
)
from surrogate.train import load_model
from surrogate.predict import rollout_surrogate
from telemetry.logger import TelemetryTracker, JsonlLogger, get_git_commit, check_memory_or_fail, report_path_for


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


def make_scfg(cfg: dict) -> StefanConfig:
    base = base_cfg_from(cfg)
    allowed = {f.name for f in StefanConfig.__dataclass_fields__.values()}
    return StefanConfig(**{k: v for k, v in base.items() if k in allowed})


def percentile(vals, p):
    if not vals:
        return 0.0
    s = sorted(vals)
    k = (len(s) - 1) * p / 100.0
    f = int(k)
    c = min(f + 1, len(s) - 1)
    return s[f] + (k - f) * (s[c] - s[f])


def stats(values):
    arr = np.array(values, dtype=float)
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "values": [float(x) for x in arr],
    }


def run_baseline_once(scfg: StefanConfig, n_rollout: int, save_every: int):
    max_steps = n_rollout * save_every
    tracker = TelemetryTracker(sample_interval_s=0.05)
    tracker.start()
    t0 = time.perf_counter()
    res = run_baseline(scfg, record_every=save_every, max_steps=max_steps)
    wall = time.perf_counter() - t0
    tracker.stop()
    for s in res["step_times_s"]:
        tracker.record_step(float(s))
    step_ms = [s * 1000 for s in res["step_times_s"]]
    n = max(1, int(len(step_ms) * 0.01))
    worst = sorted(step_ms, reverse=True)[:n]
    return {
        "wall_clock_s": wall,
        "rss_peak_mb": tracker.rss_peak_mb,
        "p95_step_ms": percentile(step_ms, 95),
        "p99_step_ms": percentile(step_ms, 99),
        "one_percent_low_ms": sum(worst) / len(worst) if worst else 0.0,
        "conservation_residual": enthalpy_balance_residual(res["T"], scfg, scfg.dt * scfg.save_every),
        "result": res,
    }


def run_surrogate_once(model, cfg: dict, T0: np.ndarray, n_rollout: int):
    tracker = TelemetryTracker(sample_interval_s=0.05)
    tracker.start()
    t0 = time.perf_counter()
    res = rollout_surrogate(model, T0, cfg, n_steps=n_rollout, device="cpu")
    wall = time.perf_counter() - t0
    tracker.stop()
    for s in res["step_times_s"]:
        tracker.record_step(float(s))
    step_ms = [s * 1000 for s in res["step_times_s"]]
    n = max(1, int(len(step_ms) * 0.01))
    worst = sorted(step_ms, reverse=True)[:n]
    scfg = make_scfg(cfg)
    cons = enthalpy_balance_residual(res["T"], scfg, scfg.dt * scfg.save_every)
    return {
        "wall_clock_s": wall,
        "rss_peak_mb": tracker.rss_peak_mb,
        "p95_step_ms": percentile(step_ms, 95),
        "p99_step_ms": percentile(step_ms, 99),
        "one_percent_low_ms": sum(worst) / len(worst) if worst else 0.0,
        "conservation_residual": cons,
        "result": res,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.json")
    ap.add_argument("--model", default="models/fno2d_best.pt")
    ap.add_argument("--out", default="logs/benchmarks.jsonl")
    ap.add_argument("--report", default=None, help="Ruta del reporte; por defecto reports/ para logs/ y <dir_de_--out> en otros casos")
    ap.add_argument("--runs", type=int, default=None)
    ap.add_argument("--warmup", type=int, default=None)
    ap.add_argument("--rollout", type=int, default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    runs = args.runs or cfg["benchmark"]["measured_runs"]
    warmup = args.warmup if args.warmup is not None else cfg["benchmark"]["warmup_runs"]
    rollout = args.rollout or cfg["benchmark"]["rollout_windows"]

    model = load_model(args.model, device="cpu")
    scfg = make_scfg(cfg)
    from baseline.stefan_2d import initial_conditions
    T0, _, _, _ = initial_conditions(scfg)

    logger = JsonlLogger(args.out)
    commit = get_git_commit(ROOT)

    # warmup
    for i in range(warmup):
        print(f"[bench] warmup {i+1}/{warmup}")
        run_baseline_once(scfg, rollout, cfg["time"]["save_every"])
        run_surrogate_once(model, cfg, T0, rollout)

    baseline_runs = []
    surrogate_runs = []
    for i in range(runs):
        print(f"[bench] measured run {i+1}/{runs}")
        check_memory_or_fail()
        b = run_baseline_once(scfg, rollout, cfg["time"]["save_every"])
        s = run_surrogate_once(model, cfg, T0, rollout)
        # l2 on final state
        l2 = l2_relative_error(s["result"]["T"][-1], b["result"]["T"][-1])
        b_sum = {k: v for k, v in b.items() if k != "result"}
        s_sum = {k: v for k, v in s.items() if k != "result"}
        b_sum["l2_error"] = None
        s_sum["l2_error"] = l2
        b_sum["speedup_vs_baseline"] = 1.0
        s_sum["speedup_vs_baseline"] = b["wall_clock_s"] / max(s["wall_clock_s"], 1e-9)
        baseline_runs.append(b_sum)
        surrogate_runs.append(s_sum)

        logger.log({
            "commit": commit, "seed": cfg["project"]["seed"], "option": "A", "mode": "baseline",
            "wall_clock_s": b_sum["wall_clock_s"], "rss_peak_mb": b_sum["rss_peak_mb"], "vram_peak_mb": None,
            "p95_step_ms": b_sum["p95_step_ms"], "p99_step_ms": b_sum["p99_step_ms"],
            "one_percent_low_ms": b_sum["one_percent_low_ms"], "l2_error": None,
            "conservation_residual": b_sum["conservation_residual"],
            "notes": f"bench_run={i+1}/{runs},rollout={rollout}"
        })
        logger.log({
            "commit": commit, "seed": cfg["project"]["seed"], "option": "A", "mode": "surrogate",
            "wall_clock_s": s_sum["wall_clock_s"], "rss_peak_mb": s_sum["rss_peak_mb"], "vram_peak_mb": None,
            "p95_step_ms": s_sum["p95_step_ms"], "p99_step_ms": s_sum["p99_step_ms"],
            "one_percent_low_ms": s_sum["one_percent_low_ms"], "l2_error": s_sum["l2_error"],
            "conservation_residual": s_sum["conservation_residual"],
            "notes": f"bench_run={i+1}/{runs},rollout={rollout},speedup={s_sum['speedup_vs_baseline']:.2f}x"
        })

    speedups = [s["speedup_vs_baseline"] for s in surrogate_runs]
    l2s = [s["l2_error"] for s in surrogate_runs]
    report = {
        "commit": commit,
        "seed": cfg["project"]["seed"],
        "option": "A",
        "runs": runs,
        "warmup": warmup,
        "rollout": rollout,
        "baseline": {
            "wall_clock_s": stats([b["wall_clock_s"] for b in baseline_runs]),
            "rss_peak_mb": stats([b["rss_peak_mb"] for b in baseline_runs]),
            "p95_step_ms": stats([b["p95_step_ms"] for b in baseline_runs]),
            "conservation_residual": stats([b["conservation_residual"] for b in baseline_runs]),
        },
        "surrogate": {
            "wall_clock_s": stats([s["wall_clock_s"] for s in surrogate_runs]),
            "rss_peak_mb": stats([s["rss_peak_mb"] for s in surrogate_runs]),
            "p95_step_ms": stats([s["p95_step_ms"] for s in surrogate_runs]),
            "conservation_residual": stats([s["conservation_residual"] for s in surrogate_runs]),
            "l2_error": stats(l2s),
        },
        "speedup": stats(speedups),
        "hito_1_pass": float(np.mean(speedups)) >= 5.0,
        "hito_1_note": "Speedup measured as baseline_wall_clock / surrogate_wall_clock for same rollout horizon and resolution.",
    }
    report_path = report_path_for(args.out, "benchmark_report.json", args.report)
    os.makedirs(os.path.dirname(os.path.abspath(report_path)), exist_ok=True)
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))
    print(f"[bench] wrote {report_path}")


if __name__ == "__main__":
    main()
