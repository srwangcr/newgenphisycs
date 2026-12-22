from __future__ import annotations

import time
from typing import Dict, List

import numpy as np
import torch

from surrogate.fno2d import build_input
from baseline.stefan_2d import liquid_fraction


def predict_next(model, T: np.ndarray, phi: np.ndarray, cfg_physics: Dict, device: str = "cpu") -> np.ndarray:
    """Predict next temperature field from current T, phi."""
    model.eval()
    with torch.no_grad():
        Tin = torch.from_numpy(T.astype(np.float32)).unsqueeze(0).unsqueeze(0)
        phiin = torch.from_numpy(phi.astype(np.float32)).unsqueeze(0).unsqueeze(0)
        x = build_input(Tin, phiin).to(device)
        y = model(x)
        return y.squeeze().cpu().numpy().astype(np.float64)


def rollout_surrogate(model, T0: np.ndarray, cfg: Dict, n_steps: int, device: str = "cpu") -> Dict[str, np.ndarray]:
    """Autoregressive rollout: each step predicts next state after one 'rollout window'."""
    phys = cfg["physics"]
    t_sol = phys["t_solidus"]
    t_liq = phys["t_liquidus"]

    T = T0.astype(np.float64).copy()
    phi = liquid_fraction(T, t_sol, t_liq)
    snaps_T = [T.copy()]
    snaps_phi = [phi.copy()]
    step_times = []

    # warmup
    _ = predict_next(model, T, phi, phys, device=device)

    for _ in range(n_steps):
        t0 = time.perf_counter()
        T = predict_next(model, T, phi, phys, device=device)
        # enforce physical-ish bounds from BC context
        T[0, :] = phys["t_left_hot"]
        T[-1, :] = phys["t_right_cold"]
        T[:, 0] = T[:, 1]
        T[:, -1] = T[:, -2]
        phi = liquid_fraction(T, t_sol, t_liq)
        step_times.append(time.perf_counter() - t0)
        snaps_T.append(T.copy())
        snaps_phi.append(phi.copy())

    return {
        "T": np.stack(snaps_T),
        "phi": np.stack(snaps_phi),
        "step_times_s": np.array(step_times),
        "wall_clock_s": np.array(sum(step_times)),
    }
