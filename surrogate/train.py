from __future__ import annotations

import json
import os
import time
from typing import Dict

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from surrogate.fno2d import FNO2D, build_input
from surrogate.dataset import StefanPairDataset
from telemetry.logger import TelemetryTracker, check_memory_or_fail


def train_fno(
    train_data: Dict[str, np.ndarray],
    val_data: Dict[str, np.ndarray],
    cfg: Dict,
    model_dir: str,
    seed: int = 42,
    device: str = "cpu",
) -> Dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    os.makedirs(model_dir, exist_ok=True)

    scfg = cfg["surrogate"]
    model = FNO2D(
        in_channels=scfg["in_channels"],
        out_channels=scfg["out_channels"],
        modes1=scfg["modes1"],
        modes2=scfg["modes2"],
        width=scfg["width"],
        n_layers=scfg["n_layers"],
    ).to(device)

    n_params = model.count_parameters()
    print(f"[train] FNO params: {n_params}")

    train_ds = StefanPairDataset(train_data)
    val_ds = StefanPairDataset(val_data)
    # Generador explícito: el orden de los batches depende solo de `seed`, no del RNG global
    train_gen = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=scfg["batch_size"], shuffle=True, generator=train_gen)
    val_loader = DataLoader(val_ds, batch_size=scfg["batch_size"], shuffle=False)

    opt = torch.optim.AdamW(model.parameters(), lr=scfg["learning_rate"], weight_decay=scfg["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=scfg["epochs"])
    loss_fn = nn.MSELoss()

    tracker = TelemetryTracker(sample_interval_s=0.1)
    tracker.start()

    history = {"train_loss": [], "val_loss": [], "epoch_time_s": []}
    best_val = float("inf")
    best_path = os.path.join(model_dir, "fno2d_best.pt")

    # warmup
    model.train()
    for T_in, phi_in, T_out in train_loader:
        x = build_input(T_in, phi_in).to(device)
        y = T_out.to(device)
        pred = model(x)
        loss = loss_fn(pred, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        break
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=scfg["epochs"])  # reset

    for epoch in range(1, scfg["epochs"] + 1):
        e0 = time.perf_counter()
        model.train()
        train_losses = []
        for T_in, phi_in, T_out in train_loader:
            check_memory_or_fail()
            x = build_input(T_in, phi_in).to(device)
            y = T_out.to(device)
            pred = model(x)
            loss = loss_fn(pred, y)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            train_losses.append(float(loss.item()))
        sched.step()

        model.eval()
        val_losses = []
        with torch.no_grad():
            for T_in, phi_in, T_out in val_loader:
                x = build_input(T_in, phi_in).to(device)
                y = T_out.to(device)
                pred = model(x)
                loss = loss_fn(pred, y)
                val_losses.append(float(loss.item()))

        epoch_time = time.perf_counter() - e0
        tracker.record_step(epoch_time)
        train_loss = float(np.mean(train_losses))
        val_loss = float(np.mean(val_losses))
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["epoch_time_s"].append(epoch_time)
        print(f"[train] epoch {epoch:03d} train={train_loss:.6f} val={val_loss:.6f} t={epoch_time:.2f}s")

        if val_loss < best_val:
            best_val = val_loss
            torch.save({
                "model_state": model.state_dict(),
                "config": cfg,
                "n_params": n_params,
                "best_val": best_val,
                "epoch": epoch,
            }, best_path)

    tracker.stop()
    summary = tracker.summary()
    summary["n_params"] = n_params
    summary["best_val"] = best_val
    summary["model_path"] = best_path
    with open(os.path.join(model_dir, "train_history.json"), "w") as f:
        json.dump({"history": history, "summary": summary}, f, indent=2)
    return {"history": history, "summary": summary, "model_path": best_path, "model": model}


def load_model(model_path: str, device: str = "cpu") -> FNO2D:
    ckpt = torch.load(model_path, map_location=device, weights_only=False)
    cfg = ckpt["config"]["surrogate"]
    model = FNO2D(
        in_channels=cfg["in_channels"],
        out_channels=cfg["out_channels"],
        modes1=cfg["modes1"],
        modes2=cfg["modes2"],
        width=cfg["width"],
        n_layers=cfg["n_layers"],
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model
