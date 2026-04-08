from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Iterable, List, Tuple

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


class ContextMLP(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden: int = 64, depth: int = 2):
        super().__init__()
        layers: List[nn.Module] = []
        d = in_dim
        for _ in range(depth):
            layers += [nn.Linear(d, hidden), nn.Tanh()]
            d = hidden
        layers += [nn.Linear(d, out_dim)]
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class AffineCoupling(nn.Module):
    def __init__(self, mask_first: bool, context_dim: int, hidden: int = 64):
        super().__init__()
        self.mask_first = mask_first
        self.net = ContextMLP(in_dim=1 + context_dim, out_dim=2, hidden=hidden, depth=2)

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x1 = x[:, :1]
        x2 = x[:, 1:2]
        base = x1 if self.mask_first else x2
        inp = torch.cat([base, c], dim=-1)
        s_t = self.net(inp)
        log_s = 0.5 * torch.tanh(s_t[:, :1])
        t = s_t[:, 1:2]
        if self.mask_first:
            y1 = x1
            y2 = x2 * torch.exp(log_s) + t
            logdet = log_s.squeeze(-1)
        else:
            y2 = x2
            y1 = x1 * torch.exp(log_s) + t
            logdet = log_s.squeeze(-1)
        return torch.cat([y1, y2], dim=-1), logdet

    def inverse(self, y: torch.Tensor, c: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        y1 = y[:, :1]
        y2 = y[:, 1:2]
        base = y1 if self.mask_first else y2
        inp = torch.cat([base, c], dim=-1)
        s_t = self.net(inp)
        log_s = 0.5 * torch.tanh(s_t[:, :1])
        t = s_t[:, 1:2]
        if self.mask_first:
            x1 = y1
            x2 = (y2 - t) * torch.exp(-log_s)
            logdet = -log_s.squeeze(-1)
        else:
            x2 = y2
            x1 = (y1 - t) * torch.exp(-log_s)
            logdet = -log_s.squeeze(-1)
        return torch.cat([x1, x2], dim=-1), logdet


class ConditionalRealNVP(nn.Module):
    def __init__(self, context_dim: int, n_layers: int = 6, hidden: int = 64):
        super().__init__()
        self.layers = nn.ModuleList(
            [AffineCoupling(mask_first=(i % 2 == 0), context_dim=context_dim, hidden=hidden) for i in range(n_layers)]
        )

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        logdet = torch.zeros(x.shape[0], device=x.device, dtype=x.dtype)
        z = x
        for layer in self.layers:
            z, ld = layer(z, c)
            logdet = logdet + ld
        return z, logdet

    def inverse(self, y: torch.Tensor, c: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        logdet = torch.zeros(y.shape[0], device=y.device, dtype=y.dtype)
        z = y
        for layer in reversed(self.layers):
            z, ld = layer.inverse(z, c)
            logdet = logdet + ld
        return z, logdet


def _interp_linear_impl(x: torch.Tensor, xp: torch.Tensor, fp: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    # x: [B], xp/fp: [N] ascending.
    idx = torch.bucketize(x, xp)
    idx = torch.clamp(idx, 1, xp.numel() - 1)
    x0 = xp[idx - 1]
    x1 = xp[idx]
    y0 = fp[idx - 1]
    y1 = fp[idx]
    t = (x - x0) / (x1 - x0 + 1e-12)
    y = y0 + t * (y1 - y0)
    slope = (y1 - y0) / (x1 - x0 + 1e-12)
    return y, slope


class ThinChartTables:
    def __init__(self, tables: Dict[int, Dict[str, np.ndarray]], sensor_y_values: np.ndarray, device: torch.device):
        self.sensor_y_values = torch.tensor(sensor_y_values, dtype=torch.float32, device=device)
        self.tables: Dict[int, Dict[str, torch.Tensor]] = {}
        for ctx, d in tables.items():
            self.tables[int(ctx)] = {
                k: torch.tensor(v, dtype=torch.float32, device=device) for k, v in d.items()
            }

    def g_and_slope(self, q: torch.Tensor, ctx_idx: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        # q: [B], ctx_idx: [B]
        g = torch.empty_like(q)
        slope = torch.empty_like(q)
        qmin = torch.empty_like(q)
        qmax = torch.empty_like(q)
        for ctx, tab in self.tables.items():
            mask = ctx_idx == ctx
            if not torch.any(mask):
                continue
            qq = q[mask]
            gg, ss = _interp_linear_impl(qq, tab["q"], tab["p"])
            g[mask] = gg
            slope[mask] = ss
            qmin[mask] = tab["q_min"].item()
            qmax[mask] = tab["q_max"].item()
        return g, slope, qmin, qmax

    def q_range(self, ctx_idx: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        qmin = torch.empty_like(ctx_idx, dtype=torch.float32)
        qmax = torch.empty_like(ctx_idx, dtype=torch.float32)
        for ctx, tab in self.tables.items():
            mask = ctx_idx == ctx
            if not torch.any(mask):
                continue
            qmin[mask] = tab["q_min"].item()
            qmax[mask] = tab["q_max"].item()
        return qmin, qmax


@dataclass
class LossTerms:
    total: torch.Tensor
    exact_nll: torch.Tensor
    n_penalty: torch.Tensor
    range_penalty: torch.Tensor
    symp_penalty: torch.Tensor
    identity_penalty: torch.Tensor
    warmstart: torch.Tensor


class AnchoredFlowModel(nn.Module):
    def __init__(self, chart: ThinChartTables, context_dim: int = 1, n_layers: int = 6, hidden: int = 64):
        super().__init__()
        self.chart = chart
        self.flow = ConditionalRealNVP(context_dim=context_dim, n_layers=n_layers, hidden=hidden)

    def inverse_to_chart(self, x_real: torch.Tensor, c: torch.Tensor, ctx_idx: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        z, _ = self.flow.inverse(x_real, c)
        q = z[:, 0]
        p = z[:, 1]
        g, gprime, qmin, qmax = self.chart.g_and_slope(q, ctx_idx)
        n = p - g
        return q, n, g, gprime, z

    def forward_from_q(self, q: torch.Tensor, c: torch.Tensor, ctx_idx: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        g, gprime, _, _ = self.chart.g_and_slope(q, ctx_idx)
        z = torch.stack([q, g], dim=-1)
        x, _ = self.flow.forward(z, c)
        return x, gprime

    def tangent_norm(self, q: torch.Tensor, c: torch.Tensor, ctx_idx: torch.Tensor) -> torch.Tensor:
        q = q.requires_grad_(True)
        g, _gprime, _, _ = self.chart.g_and_slope(q, ctx_idx)
        z = torch.stack([q, g], dim=-1)
        x, _ = self.flow.forward(z, c)
        dx0 = torch.autograd.grad(x[:, 0].sum(), q, create_graph=True, retain_graph=True)[0]
        dx1 = torch.autograd.grad(x[:, 1].sum(), q, create_graph=True, retain_graph=True)[0]
        return torch.sqrt(dx0 * dx0 + dx1 * dx1 + 1e-12)

    def jacobian_symplectic_penalty(self, x_probe: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        x_probe = x_probe.detach().clone().requires_grad_(True)
        y, _ = self.flow.forward(x_probe, c)
        dy0_dx = torch.autograd.grad(y[:, 0].sum(), x_probe, create_graph=True, retain_graph=True)[0]
        dy1_dx = torch.autograd.grad(y[:, 1].sum(), x_probe, create_graph=True, retain_graph=True)[0]
        J = torch.stack([dy0_dx, dy1_dx], dim=1)  # [B,2,2]
        Omega = torch.tensor([[0.0, 1.0], [-1.0, 0.0]], device=x_probe.device, dtype=x_probe.dtype)
        lhs = J.transpose(1, 2) @ Omega @ J
        diff = lhs - Omega
        return (diff * diff).mean()

    def identity_penalty(self, x_probe: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        y, _ = self.flow.forward(x_probe, c)
        return ((y - x_probe) ** 2).mean()

    def warmstart_loss(self, x_thin: torch.Tensor, x_real_pair: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        y, _ = self.flow.forward(x_thin, c)
        return ((y - x_real_pair) ** 2).mean()

    def loss(
        self,
        x_real: torch.Tensor,
        c: torch.Tensor,
        ctx_idx: torch.Tensor,
        x_probe: torch.Tensor,
        x_thin_pair: torch.Tensor | None = None,
        x_real_pair: torch.Tensor | None = None,
        lambda_n: float = 20.0,
        lambda_range: float = 20.0,
        lambda_symp: float = 1.0,
        lambda_id: float = 0.01,
        lambda_warm: float = 0.0,
    ) -> LossTerms:
        q, n, _g, _gprime, _z = self.inverse_to_chart(x_real, c, ctx_idx)
        qmin, qmax = self.chart.q_range(ctx_idx)
        in_range_low = F.relu(qmin - q)
        in_range_high = F.relu(q - qmax)
        range_pen = (in_range_low ** 2 + in_range_high ** 2).mean()
        tangent = self.tangent_norm(q, c, ctx_idx)
        base_logp = -torch.log((qmax - qmin).clamp_min(1e-6))
        exact_nll = (-base_logp + torch.log(tangent + 1e-12)).mean()
        n_pen = (n * n).mean()
        symp_pen = torch.tensor(0.0, device=x_real.device)
        if lambda_symp > 0.0:
            symp_pen = self.jacobian_symplectic_penalty(x_probe, c)
        id_pen = torch.tensor(0.0, device=x_real.device)
        if lambda_id > 0.0:
            id_pen = self.identity_penalty(x_probe, c)
        warm = torch.tensor(0.0, device=x_real.device)
        if x_thin_pair is not None and x_real_pair is not None and lambda_warm > 0.0:
            warm = self.warmstart_loss(x_thin_pair, x_real_pair, c)
        total = exact_nll + lambda_n * n_pen + lambda_range * range_pen + lambda_symp * symp_pen + lambda_id * id_pen + lambda_warm * warm
        return LossTerms(total, exact_nll, n_pen, range_pen, symp_pen, id_pen, warm)


def make_context_tensor(sensor_y: torch.Tensor, sensor_y_scale: float = 4.0) -> torch.Tensor:
    return (sensor_y[:, None] / sensor_y_scale).to(torch.float32)
