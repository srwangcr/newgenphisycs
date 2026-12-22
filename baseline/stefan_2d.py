"""
Baseline numérico limpio: difusión térmica 2D con cambio de fase (formulación entalpía).
Discretización: diferencias finitas explícitas en malla regular, bucle compilado con Numba.

Variables:
- H: entalpía volumétrica
- T: temperatura (derivada de H)
- phi: fracción líquida en [0,1]

Se compara SIEMPRE en el mismo dominio/resolución que el surrogado.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
from numba import njit


@dataclass
class StefanConfig:
    nx: int = 128
    ny: int = 128
    lx: float = 1.0
    ly: float = 1.0
    k_solid: float = 1.0
    k_liquid: float = 1.0
    rho: float = 1.0
    cp_solid: float = 1.0
    cp_liquid: float = 1.0
    latent_heat: float = 0.3
    t_solidus: float = -0.05
    t_liquidus: float = 0.05
    t_left_hot: float = 1.0
    t_right_cold: float = -1.0
    t_init_cold: float = -1.0
    initial_interface_x: float = 0.2
    dt: float = 7e-6
    nt: int = 4000
    save_every: int = 200

    @property
    def dx(self) -> float:
        return self.lx / (self.nx - 1)

    @property
    def dy(self) -> float:
        return self.ly / (self.ny - 1)


def make_grid(cfg: StefanConfig) -> Tuple[np.ndarray, np.ndarray]:
    x = np.linspace(0.0, cfg.lx, cfg.nx, dtype=np.float64)
    y = np.linspace(0.0, cfg.ly, cfg.ny, dtype=np.float64)
    X, Y = np.meshgrid(x, y, indexing="ij")
    return X, Y


def liquid_fraction(T: np.ndarray, t_sol: float, t_liq: float) -> np.ndarray:
    phi = (T - t_sol) / max(t_liq - t_sol, 1e-12)
    return np.clip(phi, 0.0, 1.0)


def enthalpy_from_temperature(T: np.ndarray, cfg: StefanConfig) -> np.ndarray:
    phi = liquid_fraction(T, cfg.t_solidus, cfg.t_liquidus)
    cp = cfg.cp_solid + phi * (cfg.cp_liquid - cfg.cp_solid)
    # Reference H=0 at T=0 in solid phase (relative energy)
    return cfg.rho * (cp * T + cfg.latent_heat * phi)


def temperature_from_enthalpy(H: np.ndarray, cfg: StefanConfig) -> np.ndarray:
    """Analytic inversion for piecewise-linear enthalpy-temperature relation."""
    rho = cfg.rho
    cp_s = cfg.cp_solid
    cp_l = cfg.cp_liquid
    L = cfg.latent_heat
    Ts = cfg.t_solidus
    Tl = cfg.t_liquidus

    Hs = rho * cp_s * Ts  # phi=0
    Hl = rho * (cp_l * Tl + L)  # phi=1

    T = np.empty_like(H)
    solid = H <= Hs
    mushy = (H > Hs) & (H < Hl)
    liquid = ~ (solid | mushy)

    T[solid] = H[solid] / max(rho * cp_s, 1e-12)

    if np.any(mushy):
        if abs(cp_s - cp_l) < 1e-12:
            cp = cp_s
            denom = rho * (cp + L / max(Tl - Ts, 1e-12))
            T[mushy] = Ts + (H[mushy] - Hs) / max(denom, 1e-12)
        else:
            dT = max(Tl - Ts, 1e-12)
            a = (cp_l - cp_s) / dT
            b = cp_s - (cp_l - cp_s) * Ts / dT + L / dT
            c = -L * Ts / dT - H[mushy] / rho
            disc = np.maximum(b * b - 4 * a * c, 0.0)
            Tm = (-b + np.sqrt(disc)) / (2 * a + 1e-30)
            T[mushy] = np.clip(Tm, Ts, Tl)

    T[liquid] = (H[liquid] / rho - L) / max(cp_l, 1e-12)
    return T


@njit(cache=True)
def smooth_field_numba(T: np.ndarray, passes: int) -> np.ndarray:
    out = T.copy()
    for _ in range(passes):
        tmp = out.copy()
        for i in range(1, T.shape[0] - 1):
            for j in range(1, T.shape[1] - 1):
                tmp[i, j] = 0.5 * out[i, j] + 0.125 * (
                    out[i - 1, j] + out[i + 1, j] + out[i, j - 1] + out[i, j + 1]
                )
        out = tmp
    return out


def smooth_field(T: np.ndarray, passes: int = 2) -> np.ndarray:
    return smooth_field_numba(T.astype(np.float64), passes)


def initial_conditions(cfg: StefanConfig) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    X, Y = make_grid(cfg)
    interface = cfg.initial_interface_x + 0.03 * np.sin(2 * math.pi * Y / max(cfg.ly, 1e-12))
    T = np.where(X < interface, cfg.t_left_hot, cfg.t_init_cold).astype(np.float64)
    T = smooth_field(T, passes=2)
    apply_dirichlet_bc(T, cfg)
    H = enthalpy_from_temperature(T, cfg)
    phi = liquid_fraction(T, cfg.t_solidus, cfg.t_liquidus)
    return T, H.astype(np.float64), phi.astype(np.float64), X


def apply_dirichlet_bc(T: np.ndarray, cfg: StefanConfig) -> None:
    T[0, :] = cfg.t_left_hot
    T[-1, :] = cfg.t_right_cold
    # insulated top/bottom (zero-flux)
    T[:, 0] = T[:, 1]
    T[:, -1] = T[:, -2]


def conductivity_from_phi(phi: np.ndarray, cfg: StefanConfig) -> np.ndarray:
    return cfg.k_solid + phi * (cfg.k_liquid - cfg.k_solid)


@njit(cache=True)
def step_explicit(H: np.ndarray, T: np.ndarray, k: np.ndarray, dx: float, dy: float, dt: float) -> np.ndarray:
    """One explicit finite-volume step on enthalpy. Top/bottom zero-flux; left/right overwritten after."""
    nx, ny = H.shape
    Hn = H.copy()
    inv_dx2 = 1.0 / (dx * dx)
    inv_dy2 = 1.0 / (dy * dy)
    for i in range(1, nx - 1):
        for j in range(0, ny):
            jm = j - 1 if j > 0 else j
            jp = j + 1 if j < ny - 1 else j
            kx_r = 0.5 * (k[i, j] + k[i + 1, j])
            kx_l = 0.5 * (k[i, j] + k[i - 1, j])
            ky_u = 0.5 * (k[i, j] + k[i, jp])
            ky_d = 0.5 * (k[i, j] + k[i, jm])
            flux_x = (kx_r * (T[i + 1, j] - T[i, j]) - kx_l * (T[i, j] - T[i - 1, j])) * inv_dx2
            flux_y = (ky_u * (T[i, jp] - T[i, j]) - ky_d * (T[i, j] - T[i, jm])) * inv_dy2
            Hn[i, j] = H[i, j] + dt * (flux_x + flux_y)
    # keep boundaries as-is (will be reset from BC)
    for j in range(ny):
        Hn[0, j] = H[0, j]
        Hn[-1, j] = H[-1, j]
    return Hn


@njit(cache=True)
def boundary_heat_flux(T: np.ndarray, k: np.ndarray, dx: float, dy: float) -> float:
    """Net heat inflow through Dirichlet left/right boundaries (integrated over y).
    Positive means net energy entering domain.
    """
    nx, ny = T.shape
    # left boundary at i=0: flux into domain = k * (T0 - T1)? compute gradient at face
    # face between 0 and 1: q = -k * dT/dx; inflow at left = -q = k*(T0-T1)/dx
    inflow = 0.0
    outflow = 0.0
    for j in range(ny):
        k_left = 0.5 * (k[0, j] + k[1, j])
        k_right = 0.5 * (k[-2, j] + k[-1, j])
        inflow += k_left * (T[0, j] - T[1, j]) / dx * dy
        # outflow at right boundary (leaving domain): k*(T_{n-2}-T_{n-1})/dx * (-?) better use q = -k*dT/dx
        # net inflow at right face = -(-k*(T[-1]-T[-2])/dx) = k*(T[-1]-T[-2])/dx (positive if hotter inside)
        outflow += k_right * (T[-2, j] - T[-1, j]) / dx * dy
    # net = inflow_left + inflow_right (inflow_right negative when heat leaves)
    # inflow_left = k*(T0-T1)/dx
    # inflow_right = k*(Tn-1-Tn-2)? wait: at right boundary, outward normal is +x
    # flux outward = -k * (Tn-1 - Tn-2)/dx. Net inflow = -flux_outward = k*(Tn-1-Tn-2)/dx
    # so total net inflow = k_left*(T0-T1)/dx + k_right*(Tn-1-Tn-2)/dx
    net = 0.0
    for j in range(ny):
        k_l = 0.5 * (k[0, j] + k[1, j])
        k_r = 0.5 * (k[-2, j] + k[-1, j])
        net += (k_l * (T[0, j] - T[1, j]) / dx + k_r * (T[-1, j] - T[-2, j]) / dx) * dy
    return net


def run_baseline(cfg: StefanConfig, record_every: int = None, max_steps: int = None) -> Dict[str, np.ndarray]:
    """Run baseline solver. Returns snapshots and diagnostics."""
    if record_every is None:
        record_every = cfg.save_every
    nt = cfg.nt if max_steps is None else min(cfg.nt, max_steps)

    T, H, phi, X = initial_conditions(cfg)
    apply_dirichlet_bc(T, cfg)
    H = enthalpy_from_temperature(T, cfg)

    snaps_T = [T.copy()]
    snaps_phi = [phi.copy()]
    total_energy = [float(np.sum(H) * cfg.dx * cfg.dy)]
    times = [0.0]
    step_times = []
    boundary_fluxes = []

    # warmup compile (not timed)
    k = conductivity_from_phi(phi, cfg)
    _ = step_explicit(H, T, k, cfg.dx, cfg.dy, cfg.dt)
    _ = boundary_heat_flux(T, k, cfg.dx, cfg.dy)

    cum_boundary = 0.0
    for n in range(1, nt + 1):
        s0 = time.perf_counter()
        k = conductivity_from_phi(phi, cfg)
        flux = boundary_heat_flux(T, k, cfg.dx, cfg.dy)
        H = step_explicit(H, T, k, cfg.dx, cfg.dy, cfg.dt)
        T = temperature_from_enthalpy(H, cfg)
        apply_dirichlet_bc(T, cfg)
        # keep H consistent with Dirichlet T
        H[0, :] = enthalpy_from_temperature(T[0:1, :], cfg)[0, :]
        H[-1, :] = enthalpy_from_temperature(T[-1:, :], cfg)[0, :]
        phi = liquid_fraction(T, cfg.t_solidus, cfg.t_liquidus)
        cum_boundary += flux * cfg.dt
        step_times.append(time.perf_counter() - s0)

        if n % record_every == 0 or n == nt:
            snaps_T.append(T.copy())
            snaps_phi.append(phi.copy())
            total_energy.append(float(np.sum(H) * cfg.dx * cfg.dy))
            times.append(n * cfg.dt)
            boundary_fluxes.append(cum_boundary)

    wall = float(np.sum(step_times))
    return {
        "T": np.stack(snaps_T),           # (n_snaps, nx, ny)
        "phi": np.stack(snaps_phi),
        "H_total": np.array(total_energy),
        "times": np.array(times),
        "step_times_s": np.array(step_times),
        "wall_clock_s": np.array(wall),
        "cum_boundary_flux": np.array(boundary_fluxes) if boundary_fluxes else np.array([0.0]),
        "X": X,
    }


def enthalpy_balance_residual(snaps_T: np.ndarray, cfg: StefanConfig, dt_window: float) -> float:
    """Balance de entalpía idéntico para baseline y surrogado.

    E(t) = ∫ H(T(t)) dΩ  (incluye calor latente vía φ)
    Q_acum = ∫ Q_frontera dt  (trapecio sobre snapshots consecutivos)
    residual = |(E_N - E_0) - Q_acum| / (|E_0| + |Q_acum|)

    Al aplicar exactamente la misma función a las secuencias T de ambos solvers,
    la métrica de conservación es simétrica y auditable.
    """
    E = np.empty(len(snaps_T), dtype=np.float64)
    q = np.empty(len(snaps_T), dtype=np.float64)
    for idx, T in enumerate(snaps_T):
        phi = liquid_fraction(T, cfg.t_solidus, cfg.t_liquidus)
        H = enthalpy_from_temperature(T, cfg)
        k = conductivity_from_phi(phi, cfg)
        E[idx] = float(np.sum(H) * cfg.dx * cfg.dy)
        q[idx] = float(boundary_heat_flux(T, k, cfg.dx, cfg.dy))
    Q = float(np.sum(0.5 * (q[:-1] + q[1:])) * dt_window) if len(q) > 1 else 0.0
    denom = max(abs(E[0]) + abs(Q), 1e-12)
    return float(abs((E[-1] - E[0]) - Q) / denom)


def energy_residual(result: Dict[str, np.ndarray], cfg: StefanConfig) -> float:
    """Relative energy balance residual: |dE - Q_boundary| / (|E0| + eps).
    Uses final snapshot vs initial.
    """
    Htot = result["H_total"]
    dE = float(Htot[-1] - Htot[0])
    Q = float(result["cum_boundary_flux"][-1]) if len(result["cum_boundary_flux"]) > 0 else 0.0
    denom = max(abs(Htot[0]), abs(Q), 1e-12)
    return float(abs(dE - Q) / denom)


def l2_relative_error(pred: np.ndarray, ref: np.ndarray) -> float:
    denom = float(np.linalg.norm(ref.ravel()))
    if denom < 1e-12:
        return float(np.linalg.norm((pred - ref).ravel()))
    return float(np.linalg.norm((pred - ref).ravel()) / denom)
