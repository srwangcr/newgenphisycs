"""
Fourier Neural Operator 2D ligero para predecir el siguiente estado de temperatura.

Diseño compacto (para 16GB RAM, CPU):
- 4 Fourier layers
- modes=12, width=20
- entrada: [T, phi, x, y] (4 canales)
- salida: T_next (1 canal)

Entrenable y ejecutable en CPU (Ryzen 5 3400G).
"""
from __future__ import annotations

import math
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class SpectralConv2d(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, modes1: int, modes2: int):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes1 = modes1
        self.modes2 = modes2
        scale = 1 / (in_channels * out_channels)
        self.weights1 = nn.Parameter(scale * torch.randn(in_channels, out_channels, modes1, modes2, dtype=torch.cfloat))
        self.weights2 = nn.Parameter(scale * torch.randn(in_channels, out_channels, modes1, modes2, dtype=torch.cfloat))

    def compl_mul2d(self, input: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        # (batch, in, x, y) * (in, out, x, y) -> (batch, out, x, y)
        return torch.einsum("bixy,ioxy->boxy", input, weights)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batchsize = x.shape[0]
        # FFT
        x_ft = torch.fft.rfft2(x)
        out_ft = torch.zeros(batchsize, self.out_channels, x.size(-2), x.size(-1) // 2 + 1,
                             dtype=torch.cfloat, device=x.device)
        m1 = min(self.modes1, x_ft.size(-2))
        m2 = min(self.modes2, x_ft.size(-1))
        out_ft[:, :, :m1, :m2] = self.compl_mul2d(x_ft[:, :, :m1, :m2], self.weights1[:, :, :m1, :m2])
        out_ft[:, :, -m1:, :m2] = self.compl_mul2d(x_ft[:, :, -m1:, :m2], self.weights2[:, :, :m1, :m2])
        x = torch.fft.irfft2(out_ft, s=(x.size(-2), x.size(-1)))
        return x


class FNOBlock2d(nn.Module):
    def __init__(self, width: int, modes1: int, modes2: int):
        super().__init__()
        self.spectral = SpectralConv2d(width, width, modes1, modes2)
        self.pointwise = nn.Conv2d(width, width, 1)
        self.norm = nn.GroupNorm(4, width)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.spectral(x) + self.pointwise(x)
        y = self.norm(y)
        return F.gelu(y)


class FNO2D(nn.Module):
    """Lightweight FNO predicting the temperature *increment* over one rollout window.

    Residual formulation (T_next = T + delta) preserves the identity at init,
    improves long autoregressive stability and reduces data requirements.
    """

    def __init__(self, in_channels: int = 4, out_channels: int = 1, modes1: int = 8, modes2: int = 8,
                 width: int = 16, n_layers: int = 3, residual: bool = True):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes1 = modes1
        self.modes2 = modes2
        self.width = width
        self.residual = residual

        self.lift = nn.Conv2d(in_channels, width, 1)
        self.blocks = nn.ModuleList([FNOBlock2d(width, modes1, modes2) for _ in range(n_layers)])
        self.proj1 = nn.Conv2d(width, width, 1)
        self.proj2 = nn.Conv2d(width, out_channels, 1)
        if residual:
            nn.init.normal_(self.proj2.weight, std=1e-3)
            nn.init.zeros_(self.proj2.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, H, W), channel 0 is T
        h = self.lift(x)
        for block in self.blocks:
            h = block(h)
        h = F.gelu(self.proj1(h))
        delta = self.proj2(h)
        if self.residual:
            return x[:, :1, :, :] + delta
        return delta

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def make_coord_channels(nx: int, ny: int, device=None, dtype=torch.float32) -> torch.Tensor:
    xs = torch.linspace(0.0, 1.0, nx, device=device, dtype=dtype)
    ys = torch.linspace(0.0, 1.0, ny, device=device, dtype=dtype)
    X, Y = torch.meshgrid(xs, ys, indexing="ij")
    return torch.stack([X, Y], dim=0)  # (2, nx, ny)


def build_input(T: torch.Tensor, phi: torch.Tensor) -> torch.Tensor:
    """T, phi: (B,1,H,W) or (B,H,W). Returns (B,4,H,W) with coord channels."""
    if T.dim() == 3:
        T = T.unsqueeze(1)
    if phi.dim() == 3:
        phi = phi.unsqueeze(1)
    b, _, h, w = T.shape
    coords = make_coord_channels(h, w, device=T.device, dtype=T.dtype).unsqueeze(0).expand(b, -1, -1, -1)
    return torch.cat([T, phi, coords], dim=1)
