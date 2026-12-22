from __future__ import annotations

import os
from typing import Dict

import numpy as np
import torch
from torch.utils.data import Dataset

from baseline.stefan_2d import run_baseline, liquid_fraction


def sample_case_params(rng: np.random.Generator, ood: bool = False) -> Dict[str, float]:
    """Sample physical/case parameters. OOD shifts ranges but stays numerically stable."""
    if not ood:
        t_left = float(rng.uniform(0.7, 1.1))
        t_right = float(rng.uniform(-1.1, -0.7))
        iface = float(rng.uniform(0.12, 0.35))
        latent = float(rng.uniform(0.22, 0.38))
        k = float(rng.uniform(0.8, 1.2))
    else:
        # shifted but stable: dt=7e-6 requires k <= ~2.2 for nx=128
        t_left = float(rng.uniform(1.1, 1.4))
        t_right = float(rng.uniform(-1.4, -1.1))
        iface = float(rng.uniform(0.35, 0.55))
        latent = float(rng.uniform(0.38, 0.55))
        k = float(rng.uniform(1.2, 1.7))
    return {
        "t_left_hot": t_left,
        "t_right_cold": t_right,
        "t_init_cold": t_right,
        "initial_interface_x": iface,
        "latent_heat": latent,
        "k_solid": k,
        "k_liquid": k,
    }


def make_config(base: Dict, overrides: Dict[str, float]):
    from baseline.stefan_2d import StefanConfig
    d = dict(base)
    d.update(overrides)
    allowed = {f.name for f in StefanConfig.__dataclass_fields__.values()}
    return StefanConfig(**{k: v for k, v in d.items() if k in allowed})


def pairs_from_case(cfg, rollout_steps: int, pairs_per_case: int, rng: np.random.Generator):
    """Run ONE baseline simulation and extract several (input,target) pairs spaced over time."""
    res = run_baseline(cfg, record_every=cfg.save_every)
    T = res["T"]  # (n_snaps, nx, ny)
    n_snaps = T.shape[0]
    valid_starts = list(range(0, n_snaps - rollout_steps))
    if not valid_starts:
        raise ValueError("Not enough snapshots for requested rollout_steps")
    chosen = np.linspace(0, len(valid_starts) - 1, min(pairs_per_case, len(valid_starts)), dtype=int)
    chosen = [valid_starts[int(i)] for i in chosen]
    out = []
    for idx in chosen:
        T_in = T[idx]
        T_out = T[idx + rollout_steps]
        phi_in = liquid_fraction(T_in, cfg.t_solidus, cfg.t_liquidus)
        phi_out = liquid_fraction(T_out, cfg.t_solidus, cfg.t_liquidus)
        out.append((T_in.astype(np.float32), phi_in.astype(np.float32),
                    T_out.astype(np.float32), phi_out.astype(np.float32)))
    return out


def generate_dataset(
    base_cfg: Dict,
    n_cases: int,
    rollout_steps: int,
    seed: int,
    ood: bool = False,
    pairs_per_case: int = 4,
    max_train_steps_per_sample: int = None,
) -> Dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    Ts_in, phis_in, Ts_out, phis_out, params = [], [], [], [], []
    for i in range(n_cases):
        overrides = sample_case_params(rng, ood=ood)
        cfg = make_config(base_cfg, overrides)
        if max_train_steps_per_sample is not None:
            cfg.nt = max(cfg.nt, (max_train_steps_per_sample + 2) * cfg.save_every)
        pairs = pairs_from_case(cfg, rollout_steps, pairs_per_case, rng)
        for (T_in, phi_in, T_out, phi_out) in pairs:
            Ts_in.append(T_in)
            phis_in.append(phi_in)
            Ts_out.append(T_out)
            phis_out.append(phi_out)
            params.append([overrides["t_left_hot"], overrides["t_right_cold"],
                           overrides["initial_interface_x"], overrides["latent_heat"], overrides["k_solid"]])
        print(f"[data] {'ood' if ood else 'id'} case {i+1}/{n_cases} -> {len(pairs)} pairs", flush=True)
    return {
        "T_in": np.stack(Ts_in),
        "phi_in": np.stack(phis_in),
        "T_out": np.stack(Ts_out),
        "phi_out": np.stack(phis_out),
        "params": np.array(params, dtype=np.float32),
    }


def save_dataset(path: str, data: Dict[str, np.ndarray], meta: Dict) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(path, **data, meta=np.array([str(meta)], dtype=object))


def load_dataset(path: str) -> Dict[str, np.ndarray]:
    d = np.load(path, allow_pickle=True)
    return {k: d[k] for k in d.files if k != "meta"}


class StefanPairDataset(Dataset):
    def __init__(self, data: Dict[str, np.ndarray]):
        self.T_in = torch.from_numpy(data["T_in"]).float().unsqueeze(1)
        self.phi_in = torch.from_numpy(data["phi_in"]).float().unsqueeze(1)
        self.T_out = torch.from_numpy(data["T_out"]).float().unsqueeze(1)

    def __len__(self) -> int:
        return self.T_in.shape[0]

    def __getitem__(self, idx: int):
        return self.T_in[idx], self.phi_in[idx], self.T_out[idx]
