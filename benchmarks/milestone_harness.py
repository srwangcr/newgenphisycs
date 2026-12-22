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
    StefanConfig, run_baseline, energy_residual, enthalpy_balance_residual,
    l2_relative_error, initial_conditions,
)
from surrogate.dataset import load_dataset
from surrogate.train import load_model
from surrogate.predict import rollout_surrogate, predict_next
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


def make_scfg(cfg: dict, overrides=None) -> StefanConfig:
    base = base_cfg_from(cfg)
    if overrides:
        base.update(overrides)
    allowed = {f.name for f in StefanConfig.__dataclass_fields__.values()}
    return StefanConfig(**{k: v for k, v in base.items() if k in allowed})


def pct(vals, p):
    if not vals:
        return 0.0
    s = sorted(vals)
    k = (len(s) - 1) * p / 100.0
    f = int(k); c = min(f + 1, len(s) - 1)
    return s[f] + (k - f) * (s[c] - s[f])


def step_stats(step_times_s):
    ms = [s * 1000 for s in step_times_s]
    n = max(1, int(len(ms) * 0.01))
    worst = sorted(ms, reverse=True)[:n]
    return {
        "p95_step_ms": pct(ms, 95),
        "p99_step_ms": pct(ms, 99),
        "one_percent_low_ms": sum(worst)/len(worst) if worst else 0.0,
    }


def hito1_speedup(model, cfg, logger, commit):
    print("\n=== HITO 1: Aceleración real ===")
    scfg = make_scfg(cfg)
    rollout = cfg["benchmark"]["rollout_windows"]
    runs = cfg["benchmark"]["measured_runs"]
    warmup = cfg["benchmark"]["warmup_runs"]
    T0, _, _, _ = initial_conditions(scfg)

    for _ in range(warmup):
        run_baseline(scfg, record_every=cfg["time"]["save_every"], max_steps=rollout * cfg["time"]["save_every"])
        rollout_surrogate(model, T0, cfg, n_steps=rollout, device="cpu")

    speedups = []
    details = []
    for i in range(runs):
        check_memory_or_fail()
        tb = TelemetryTracker(0.05); tb.start(); t0=time.perf_counter()
        bres = run_baseline(scfg, record_every=cfg["time"]["save_every"], max_steps=rollout * cfg["time"]["save_every"])
        wall_b = time.perf_counter()-t0; tb.stop()
        for s in bres["step_times_s"]: tb.record_step(float(s))
        ts = TelemetryTracker(0.05); ts.start(); t0=time.perf_counter()
        sres = rollout_surrogate(model, T0, cfg, n_steps=rollout, device="cpu")
        wall_s = time.perf_counter()-t0; ts.stop()
        for s in sres["step_times_s"]: ts.record_step(float(s))
        l2 = l2_relative_error(sres["T"][-1], bres["T"][-1])
        speedup = wall_b / max(wall_s, 1e-9)
        speedups.append(speedup)
        # Métrica de conservación IDÉNTICA para ambos: balance de entalpía + Q_frontera
        dt_window = scfg.dt * scfg.save_every
        cons_b = enthalpy_balance_residual(bres["T"], scfg, dt_window)
        cons_s = enthalpy_balance_residual(sres["T"], scfg, dt_window)
        details.append({"run": i+1, "baseline_s": wall_b, "surrogate_s": wall_s,
                        "speedup": speedup, "l2_final": l2,
                        "baseline_conservation_residual": cons_b,
                        "surrogate_conservation_residual": cons_s})
        logger.log({
            "commit": commit, "seed": cfg["project"]["seed"], "option": "A", "mode": "baseline",
            "wall_clock_s": wall_b, "rss_peak_mb": tb.rss_peak_mb, "vram_peak_mb": None,
            **step_stats(bres["step_times_s"]), "l2_error": None,
            "conservation_residual": cons_b,
            "notes": f"hito1 run={i+1} rollout={rollout}; enthalpy_balance (step-level={energy_residual(bres, scfg):.3e})"
        })
        logger.log({
            "commit": commit, "seed": cfg["project"]["seed"], "option": "A", "mode": "surrogate",
            "wall_clock_s": wall_s, "rss_peak_mb": ts.rss_peak_mb, "vram_peak_mb": None,
            **step_stats(sres["step_times_s"]), "l2_error": l2,
            "conservation_residual": cons_s,
            "notes": f"hito1 run={i+1} rollout={rollout} speedup={speedup:.2f}x; enthalpy_balance"
        })
        print(f"  run {i+1}: baseline={wall_b:.3f}s surrogate={wall_s:.3f}s speedup={speedup:.2f}x "
              f"l2={l2:.4f} cons_B={cons_b:.3e} cons_S={cons_s:.3e}")

    mean_speedup = float(np.mean(speedups))
    passed = bool(mean_speedup >= 5.0)
    return {"pass": passed, "mean_speedup": mean_speedup, "runs": details,
            "conservation_metric": "enthalpy_balance_residual (idéntico para baseline y surrogate)",
            "note": "Same domain/resolution/rollout horizon. Speedup = baseline_wall_clock / surrogate_wall_clock."}


def hito2_ood(model, cfg, logger, commit):
    print("\n=== HITO 2: Generalización OOD ===")
    test_id = load_dataset(os.path.join(cfg["paths"]["data_dir"], "test_id.npz"))
    test_ood = load_dataset(os.path.join(cfg["paths"]["data_dir"], "test_ood.npz"))
    phys = cfg["physics"]

    def eval_split(data):
        errs = []
        for i in range(len(data["T_in"])):
            pred = predict_next(model, data["T_in"][i], data["phi_in"][i], phys, device="cpu")
            errs.append(l2_relative_error(pred, data["T_out"][i]))
        return errs

    id_errs = eval_split(test_id)
    ood_errs = eval_split(test_ood)
    id_mean = float(np.mean(id_errs))
    ood_mean = float(np.mean(ood_errs))
    ood_max = float(np.max(ood_errs))
    # Pass criteria: OOD mean L2 bounded (<=0.2) and no blow-up (max <=0.5), and not wildly worse than ID
    passed = bool((ood_mean <= 0.20) and (ood_max <= 0.50) and np.isfinite(ood_mean))
    res = {
        "pass": passed,
        "id_l2_mean": id_mean, "id_l2_max": float(np.max(id_errs)),
        "ood_l2_mean": ood_mean, "ood_l2_max": ood_max,
        "criteria": "OOD mean L2 <= 0.20 and OOD max L2 <= 0.50 (no blow-up) on shifted parameter regime",
    }
    logger.log({
        "commit": commit, "seed": cfg["project"]["seed"], "option": "A", "mode": "ood_eval",
        "wall_clock_s": 0.0, "rss_peak_mb": 0.0, "vram_peak_mb": None,
        "p95_step_ms": 0.0, "p99_step_ms": 0.0, "one_percent_low_ms": 0.0,
        "l2_error": ood_mean, "conservation_residual": None,
        "notes": f"hito2 id_mean={id_mean:.4f} ood_mean={ood_mean:.4f} ood_max={ood_max:.4f}"
    })
    print(f"  ID  mean={id_mean:.4f} max={float(np.max(id_errs)):.4f}")
    print(f"  OOD mean={ood_mean:.4f} max={ood_max:.4f} pass={passed}")
    return res


def hito3_codesign(model, cfg, logger, commit):
    print("\n=== HITO 3: Co-diseño con IA (ablation con mismo presupuesto) ===")
    # Ablation: "human baseline" = receta estándar de FNO (modes=12,width=20,layers=4,
    # sin formulación residual) entrenada con el MISMO dataset y MISMOS epochs.
    # "Co-designed" = FNO ligero con formulación residual + modes/width/layers
    # ajustados al hardware y al presupuesto de memoria.
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader
    from surrogate.fno2d import FNO2D, build_input
    from surrogate.dataset import StefanPairDataset

    data_dir = cfg["paths"]["data_dir"]
    test_id = load_dataset(os.path.join(data_dir, "test_id.npz"))
    train_data = load_dataset(os.path.join(data_dir, "train.npz"))
    val_data = load_dataset(os.path.join(data_dir, "val.npz"))
    phys = cfg["physics"]
    scfg = cfg["surrogate"]
    epochs = scfg["epochs"]
    seed = cfg["project"]["seed"]

    def eval_model(m):
        errs, times = [], []
        for i in range(len(test_id["T_in"])):
            t0 = time.perf_counter()
            pred = predict_next(m, test_id["T_in"][i], test_id["phi_in"][i], phys, device="cpu")
            times.append(time.perf_counter() - t0)
            errs.append(l2_relative_error(pred, test_id["T_out"][i]))
        return float(np.mean(errs)), float(np.mean(times))

    pretrained_err, _ = eval_model(model)

    def train_paired(arch, arch_name):
        """Entrena una arquitectura con EXACTAMENTE el mismo protocolo: seed, orden de
        datos, epochs, optimizador y función de pérdida. Solo cambia la arquitectura."""
        torch.manual_seed(seed)
        m = FNO2D(in_channels=4, out_channels=1, **arch)
        opt = torch.optim.AdamW(m.parameters(), lr=scfg["learning_rate"], weight_decay=scfg["weight_decay"])
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        loss_fn = nn.MSELoss()
        loader = DataLoader(StefanPairDataset(train_data), batch_size=scfg["batch_size"], shuffle=True,
                            generator=torch.Generator().manual_seed(seed))
        m.train()
        t0 = time.perf_counter()
        for _ in range(epochs):
            for T_in, phi_in, T_out in loader:
                loss = loss_fn(m(build_input(T_in, phi_in)), T_out)
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                opt.step()
            sched.step()
        train_s = time.perf_counter() - t0
        m.eval()
        l2, infer_s = eval_model(m)
        info = {"l2_mean": l2, "mean_infer_s": infer_s, "train_wall_s": train_s,
                "n_params": sum(p.numel() for p in m.parameters())}
        print(f"  {arch_name}: l2={l2:.4f} t={infer_s*1000:.2f}ms params={info['n_params']} train={train_s:.1f}s")
        return info

    co_arch = {"modes1": scfg["modes1"], "modes2": scfg["modes2"], "width": scfg["width"],
               "n_layers": scfg["n_layers"], "residual": True}
    human_arch = {"modes1": 12, "modes2": 12, "width": 20, "n_layers": 4, "residual": False}
    codesigned = train_paired(co_arch, "co-designed (paired)")
    human_baseline = train_paired(human_arch, "human baseline (paired)")
    codesigned_err, codesigned_t = codesigned["l2_mean"], codesigned["mean_infer_s"]
    naive_err, naive_t = human_baseline["l2_mean"], human_baseline["mean_infer_s"]

    # Pareto improvement: >=20% menor error a latencia <=1.5x
    passed = bool((codesigned_err < naive_err * 0.8) and (codesigned_t <= naive_t * 1.5))
    res = {
        "pass": passed,
        "scope": "Ablation de diseño arquitectónico con presupuesto idéntico; NO prueba de descubrimiento automático por LLM",
        "same_budget": {"epochs": epochs, "dataset": "train.npz", "seed": seed,
                        "optimizer": "AdamW + CosineAnnealingLR + grad_clip=1.0",
                        "data_order_generator_seed": seed},
        "pretrained_checkpoint_l2": pretrained_err,
        "codesigned": {"modes": scfg["modes1"], "width": scfg["width"], "layers": scfg["n_layers"],
                       "residual": True, **codesigned},
        "human_baseline": {"modes": 12, "width": 20, "layers": 4, "residual": False, **human_baseline},
        "criteria": "Co-designed FNO achieves >=20% lower L2 than human-baseline FNO trained on identical data/epochs/seed, with <=1.5x latency (Pareto improvement).",
    }
    logger.log({
        "commit": commit, "seed": seed, "option": "A", "mode": "codesign_ablation",
        "wall_clock_s": codesigned["train_wall_s"] + human_baseline["train_wall_s"],
        "rss_peak_mb": 0.0, "vram_peak_mb": None,
        "p95_step_ms": 0.0, "p99_step_ms": 0.0, "one_percent_low_ms": 0.0,
        "l2_error": codesigned_err, "conservation_residual": None,
        "notes": f"hito3 paired ablation: codesigned_l2={codesigned_err:.4f} human_l2={naive_err:.4f}; same seed/epochs/data order"
    })
    print(f"  pass={passed}")
    return res


def hito4_stability(model, cfg, logger, commit, min_seconds=600):
    print(f"\n=== HITO 4: Estabilidad de memoria (>={min_seconds}s) ===")
    scfg = make_scfg(cfg)
    T0, _, _, _ = initial_conditions(scfg)
    rollout = cfg["benchmark"]["rollout_windows"]
    tracker = TelemetryTracker(sample_interval_s=1.0)
    tracker.start()
    t_start = time.perf_counter()
    iterations = 0
    step_times = []
    rss_series = []
    # alternate baseline/surrogate work to stress memory over time
    while (time.perf_counter() - t_start) < min_seconds:
        check_memory_or_fail()
        s0 = time.perf_counter()
        # surrogate rollout
        _ = rollout_surrogate(model, T0, cfg, n_steps=rollout, device="cpu")
        # small baseline chunk too
        _ = run_baseline(scfg, record_every=cfg["time"]["save_every"], max_steps=rollout * cfg["time"]["save_every"])
        dt = time.perf_counter() - s0
        step_times.append(dt)
        tracker.record_step(dt)
        rss_series.append(tracker.rss_peak_mb)
        iterations += 1
        if iterations % 10 == 0:
            elapsed = time.perf_counter() - t_start
            print(f"  iter={iterations} elapsed={elapsed:.1f}s rss_peak={tracker.rss_peak_mb:.1f}MB last={dt:.3f}s")
    tracker.stop()
    wall = time.perf_counter() - t_start
    ms = [s*1000 for s in step_times]
    n = max(1, int(len(ms)*0.01))
    worst = sorted(ms, reverse=True)[:n]
    rss_growth = (rss_series[-1] - rss_series[0]) if len(rss_series) > 1 else 0.0
    # pass: ran for >= min_seconds, no OOM (we would have thrown), RSS growth not runaway (< 500MB growth)
    passed = bool((wall >= min_seconds) and (rss_growth < 500.0))
    res = {
        "pass": passed,
        "wall_clock_s": wall,
        "iterations": iterations,
        "rss_peak_mb": tracker.rss_peak_mb,
        "rss_growth_mb": rss_growth,
        "p95_step_ms": pct(ms,95), "p99_step_ms": pct(ms,99),
        "one_percent_low_ms": sum(worst)/len(worst) if worst else 0.0,
        "criteria": f"Ran >= {min_seconds}s without OOM/thrashing; RSS growth < 500MB.",
    }
    logger.log({
        "commit": commit, "seed": cfg["project"]["seed"], "option": "A", "mode": "stability",
        "wall_clock_s": wall, "rss_peak_mb": tracker.rss_peak_mb, "vram_peak_mb": None,
        "p95_step_ms": res["p95_step_ms"], "p99_step_ms": res["p99_step_ms"],
        "one_percent_low_ms": res["one_percent_low_ms"],
        "l2_error": None, "conservation_residual": None,
        "notes": f"hito4 iterations={iterations} rss_growth_mb={rss_growth:.1f}"
    })
    print(f"  wall={wall:.1f}s iters={iterations} rss_peak={tracker.rss_peak_mb:.1f}MB growth={rss_growth:.1f}MB pass={passed}")
    return res


def hito5_physical_sanity(model, cfg, logger, commit):
    print("\n=== HITO 5: Sanidad física ===")
    scfg = make_scfg(cfg)
    T0, _, _, _ = initial_conditions(scfg)
    rollout = cfg["benchmark"]["rollout_windows"]

    dt_window = scfg.dt * scfg.save_every

    # baseline reference
    bres = run_baseline(scfg, record_every=cfg["time"]["save_every"], max_steps=rollout * cfg["time"]["save_every"])
    base_cons = enthalpy_balance_residual(bres["T"], scfg, dt_window)
    base_cons_step = energy_residual(bres, scfg)

    # surrogate rollout
    sres = rollout_surrogate(model, T0, cfg, n_steps=rollout, device="cpu")
    T_final = sres["T"][-1]
    T_init = sres["T"][0]

    # Conservación física real: balance de ENTALPÍA (con calor latente y Q_frontera),
    # idéntico al aplicado al baseline. La deriva de sum(T) se reporta solo como informativa.
    sur_cons = enthalpy_balance_residual(sres["T"], scfg, dt_window)
    t_drift_info = abs(float(np.sum(T_final)) - float(np.sum(T_init))) / max(abs(float(np.sum(T_init))), 1e-12)

    # bounds: temperatura dentro del rango físico con margen
    tmin = float(np.min(T_final))
    tmax = float(np.max(T_final))
    bound_ok = (tmin >= cfg["physics"]["t_right_cold"] - 0.5) and (tmax <= cfg["physics"]["t_left_hot"] + 0.5)

    # fracción líquida en [0,1]
    phi_final = sres["phi"][-1]
    phi_bounds_ok = float(np.min(phi_final)) >= -1e-6 and float(np.max(phi_final)) <= 1.0 + 1e-6

    # sin NaN/Inf
    finite_ok = bool(np.isfinite(T_final).all())

    # gradiente térmico izquierda > derecha (sin óptimos alucinados)
    left_mean = float(np.mean(T_final[:10, :]))
    right_mean = float(np.mean(T_final[-10:, :]))
    gradient_ok = left_mean > right_mean

    passed = bool(finite_ok and bound_ok and phi_bounds_ok and gradient_ok and (sur_cons < 0.25))
    res = {
        "pass": passed,
        "finite_ok": finite_ok,
        "bound_ok": bound_ok,
        "phi_bounds_ok": phi_bounds_ok,
        "gradient_ok": gradient_ok,
        "surrogate_conservation_residual": sur_cons,
        "baseline_conservation_residual": base_cons,
        "baseline_step_level_residual": base_cons_step,
        "t_sum_drift_informational": t_drift_info,
        "tmin": tmin, "tmax": tmax,
        "left_mean": left_mean, "right_mean": right_mean,
        "conservation_metric": "enthalpy_balance_residual = |(E_N-E_0) - Q_frontera| / (|E_0|+|Q_frontera|)",
        "criteria": "Finite, bounds within margin, phi in [0,1], left>right, enthalpy balance residual < 25% (misma fórmula que baseline).",
    }
    logger.log({
        "commit": commit, "seed": cfg["project"]["seed"], "option": "A", "mode": "sanity",
        "wall_clock_s": 0.0, "rss_peak_mb": 0.0, "vram_peak_mb": None,
        "p95_step_ms": 0.0, "p99_step_ms": 0.0, "one_percent_low_ms": 0.0,
        "l2_error": None, "conservation_residual": sur_cons,
        "notes": f"hito5 enthalpy_balance={sur_cons:.4f} (baseline={base_cons:.3e}) tmin={tmin:.3f} tmax={tmax:.3f}"
    })
    print(f"  finite={finite_ok} bounds={bound_ok} phi={phi_bounds_ok} gradient={gradient_ok} "
          f"enthalpy_balance={sur_cons:.4f} (baseline={base_cons:.3e})")
    print(f"  pass={passed}")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.json")
    ap.add_argument("--model", default="models/fno2d_best.pt")
    ap.add_argument("--out", default="logs/milestones.jsonl")
    ap.add_argument("--report", default=None, help="Ruta del reporte; por defecto reports/ para logs/ y <dir_de_--out> en otros casos")
    ap.add_argument("--stability-seconds", type=int, default=600)
    ap.add_argument("--skip-stability", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    model = load_model(args.model, device="cpu")
    logger = JsonlLogger(args.out)
    commit = get_git_commit(ROOT)

    results = {}
    results["hito1_speedup"] = hito1_speedup(model, cfg, logger, commit)
    results["hito2_ood"] = hito2_ood(model, cfg, logger, commit)
    results["hito3_codesign"] = hito3_codesign(model, cfg, logger, commit)
    if args.skip_stability:
        results["hito4_stability"] = {"pass": None, "skipped": True, "note": "Skipped by flag; run with >=600s for contract."}
    else:
        results["hito4_stability"] = hito4_stability(model, cfg, logger, commit, min_seconds=args.stability_seconds)
    results["hito5_physical_sanity"] = hito5_physical_sanity(model, cfg, logger, commit)

    # Contract decision
    h1 = results["hito1_speedup"]["pass"] is True
    h5 = results["hito5_physical_sanity"]["pass"] is True
    passed_count = sum(1 for k,v in results.items() if v.get("pass") is True)
    total = sum(1 for k,v in results.items() if v.get("pass") is not None)
    contract_pass = (passed_count >= 4) and h1 and h5

    summary = {
        "commit": commit,
        "seed": cfg["project"]["seed"],
        "option": "A",
        "passed_count": passed_count,
        "total_evaluated": total,
        "hito1_required_pass": h1,
        "hito5_required_pass": h5,
        "contract_pass": contract_pass,
        "results": results,
    }

    # Canónico: reports/milestone_report.json; runs aislados: junto a --out
    report_path = report_path_for(args.out, "milestone_report.json", args.report)
    os.makedirs(os.path.dirname(os.path.abspath(report_path)), exist_ok=True)
    with open(report_path, "w") as f:
        json.dump(summary, f, indent=2)

    logger.log({
        "commit": commit, "seed": cfg["project"]["seed"], "option": "A", "mode": "milestone_summary",
        "wall_clock_s": 0.0, "rss_peak_mb": 0.0, "vram_peak_mb": None,
        "p95_step_ms": 0.0, "p99_step_ms": 0.0, "one_percent_low_ms": 0.0,
        "l2_error": results["hito2_ood"]["ood_l2_mean"],
        "conservation_residual": results["hito5_physical_sanity"]["surrogate_conservation_residual"],
        "notes": f"contract_pass={contract_pass} passed={passed_count}/{total} h1={h1} h5={h5}"
    })

    print("\n=== RESUMEN CONTRATO ===")
    print(json.dumps({k: v.get("pass") for k,v in results.items()}, indent=2))
    print(f"Contract pass: {contract_pass} ({passed_count}/{total}, h1={h1}, h5={h5})")
    print(f"Wrote {report_path}")


if __name__ == "__main__":
    main()
