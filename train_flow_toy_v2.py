from __future__ import annotations

import argparse
import json
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch

from src.toy_lens import PRESETS, build_chart_tables, sample_common_valid_dataset
from src.flow_model import AnchoredFlowModel, ThinChartTables, make_context_tensor


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


@dataclass
class EvalMetrics:
    chamfer: float
    n_rmse: float
    q_w2: float
    curve_mse: float
    tangent_mse: float
    epoch: int
    phase: str


class FixedContextDataset:
    def __init__(
        self,
        preset: str,
        sensor_y: float,
        sensor_shift: float,
        ref_offset: float,
        angle_range_deg: float,
        n_alpha_train: int,
        n_alpha_eval: int,
    ) -> None:
        self.preset = preset
        self.sensor_y = float(sensor_y)
        self.sensor_shift = float(sensor_shift)
        self.ref_offset = float(ref_offset)
        self.angle_range_deg = float(angle_range_deg)
        self.n_alpha_train = int(n_alpha_train)
        self.n_alpha_eval = int(n_alpha_eval)

        self.train_raw = sample_common_valid_dataset(
            preset=preset,
            sensor_y_values=[sensor_y],
            sensor_shift=sensor_shift,
            ref_offset=ref_offset,
            angle_range_deg=angle_range_deg,
            n_alpha=n_alpha_train,
        )
        self.eval_raw = sample_common_valid_dataset(
            preset=preset,
            sensor_y_values=[sensor_y],
            sensor_shift=sensor_shift,
            ref_offset=ref_offset,
            angle_range_deg=angle_range_deg,
            n_alpha=n_alpha_eval,
        )
        self.chart_tables = build_chart_tables(self.train_raw)
        self.train = self._to_arrays(self.train_raw)
        self.eval = self._to_arrays(self.eval_raw)
        self.sensor_y_values = np.asarray([sensor_y], dtype=np.float32)

    @staticmethod
    def _to_arrays(raw: Dict[str, object]) -> Dict[str, np.ndarray]:
        paired = raw["paired"]
        thin = np.asarray([[t.q, t.p] for t, _r in paired], dtype=np.float32)
        real = np.asarray([[r.q, r.p] for _t, r in paired], dtype=np.float32)
        sensor_y = np.full(len(paired), float(raw["sensor_y_values"][0]), dtype=np.float32)
        ctx_ids = np.zeros(len(paired), dtype=np.int64)
        return {
            "thin": thin,
            "real": real,
            "sensor_y": sensor_y,
            "ctx_ids": ctx_ids,
        }



def pairwise_sq(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return ((a[:, None, :] - b[None, :, :]) ** 2).sum(-1)



def chamfer_distance(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    d = pairwise_sq(a, b)
    return d.min(dim=1).values.mean() + d.min(dim=0).values.mean()



def quantile_resample_sorted(x: torch.Tensor, k: int = 256) -> torch.Tensor:
    x = x.sort().values
    if x.numel() == 1:
        return x.expand(k)
    if x.numel() == k:
        return x
    xp = torch.linspace(0.0, 1.0, x.numel(), device=x.device, dtype=x.dtype)
    t = torch.linspace(0.0, 1.0, k, device=x.device, dtype=x.dtype)
    idx = torch.bucketize(t, xp)
    idx = torch.clamp(idx, 1, x.numel() - 1)
    x0 = x[idx - 1]
    x1 = x[idx]
    t0 = xp[idx - 1]
    t1 = xp[idx]
    w = (t - t0) / (t1 - t0 + 1e-12)
    return x0 + w * (x1 - x0)



def polyline_resample(points: torch.Tensor, k: int = 512) -> torch.Tensor:
    if points.shape[0] == 1:
        return points.expand(k, -1)
    seg = torch.sqrt(((points[1:] - points[:-1]) ** 2).sum(-1) + 1e-12)
    s = torch.cat([torch.zeros(1, device=points.device, dtype=points.dtype), torch.cumsum(seg, dim=0)])
    total = s[-1].clamp_min(1e-9)
    t = torch.linspace(0.0, total, k, device=points.device, dtype=points.dtype)
    idx = torch.bucketize(t, s)
    idx = torch.clamp(idx, 1, points.shape[0] - 1)
    s0 = s[idx - 1]
    s1 = s[idx]
    p0 = points[idx - 1]
    p1 = points[idx]
    w = ((t - s0) / (s1 - s0 + 1e-12)).unsqueeze(-1)
    return p0 + w * (p1 - p0)

def _unit_tangent(points: torch.Tensor) -> torch.Tensor:
    d = points[1:] - points[:-1]
    return d / (torch.linalg.norm(d, dim=-1, keepdim=True) + 1e-12)

def ordered_tangent_mse(pred: torch.Tensor, target: torch.Tensor, k: int = 512) -> torch.Tensor:
    rp = polyline_resample(pred, k)
    rt = polyline_resample(target, k)
    tp = _unit_tangent(rp)
    tt = _unit_tangent(rt)
    fwd = ((tp - tt) ** 2).mean()
    rev = ((tp - torch.flip(tt, dims=[0])) ** 2).mean()
    return torch.minimum(fwd, rev)

def ordered_curve_mse(pred: torch.Tensor, target: torch.Tensor, k: int = 512) -> torch.Tensor:
    rp = polyline_resample(pred, k)
    rt = polyline_resample(target, k)
    fwd = ((rp - rt) ** 2).mean()
    rev = ((rp - torch.flip(rt, dims=[0])) ** 2).mean()
    return torch.minimum(fwd, rev)



def to_device_arrays(split: Dict[str, np.ndarray], device: torch.device) -> Dict[str, torch.Tensor]:
    return {
        "thin": torch.tensor(split["thin"], dtype=torch.float32, device=device),
        "real": torch.tensor(split["real"], dtype=torch.float32, device=device),
        "sensor_y": torch.tensor(split["sensor_y"], dtype=torch.float32, device=device),
        "ctx_ids": torch.tensor(split["ctx_ids"], dtype=torch.long, device=device),
    }



def evaluate_model(
    model: AnchoredFlowModel,
    data_eval: Dict[str, torch.Tensor],
    spread: torch.Tensor,
    epoch: int,
    phase: str,
) -> Tuple[EvalMetrics, np.ndarray]:
    model.eval()
    with torch.enable_grad():
        x_real = data_eval["real"]
        q_thin = data_eval["thin"][:, 0]
        c = make_context_tensor(data_eval["sensor_y"])
        ctx_ids = data_eval["ctx_ids"]
        with torch.no_grad():
            x_pred, _ = model.forward_from_q(q_thin, c, ctx_ids)
        q_inv, n, _g, _gp, _z = model.inverse_to_chart(x_real, c, ctx_ids)
        qmin, qmax = model.chart.q_range(ctx_ids)
        q_thin_norm = (q_thin - qmin) / (qmax - qmin + 1e-12)
        q_inv_norm = (q_inv - qmin) / (qmax - qmin + 1e-12)
        metrics = EvalMetrics(
            chamfer=float(chamfer_distance(x_pred, x_real).detach().cpu()),
            n_rmse=float(torch.sqrt((n * n).mean()).detach().cpu()),
            q_w2=float(((quantile_resample_sorted(q_inv_norm, 256) - quantile_resample_sorted(q_thin_norm, 256)) ** 2).mean().detach().cpu()),
            curve_mse=float(ordered_curve_mse(x_pred / spread, x_real / spread, k=512).detach().cpu()),
            tangent_mse=float(ordered_tangent_mse(x_pred / spread, x_real / spread, k=512).detach().cpu()),
            epoch=epoch,
            phase=phase,
        )
    return metrics, x_pred.detach().cpu().numpy()



def plot_dense_overlay(
    thin: np.ndarray,
    real: np.ndarray,
    learned: np.ndarray,
    output_path: Path,
    title: str,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)

    ax = axes[0]
    ax.plot(thin[:, 0], thin[:, 1], label="thin", linewidth=1.2)
    ax.plot(real[:, 0], real[:, 1], label="real", linewidth=1.2)
    ax.plot(learned[:, 0], learned[:, 1], label="learned", linewidth=1.2)
    ax.set_title(f"{title} — ordered polylines")
    ax.set_xlabel("q")
    ax.set_ylabel("p")
    ax.legend()

    ax = axes[1]
    ax.scatter(thin[:, 0], thin[:, 1], s=2, alpha=0.4, label="thin")
    ax.scatter(real[:, 0], real[:, 1], s=2, alpha=0.4, label="real")
    ax.scatter(learned[:, 0], learned[:, 1], s=2, alpha=0.4, label="learned")
    ax.set_title(f"{title} — dense point sets")
    ax.set_xlabel("q")
    ax.set_ylabel("p")
    ax.legend(markerscale=3)

    fig.savefig(output_path, dpi=240)
    plt.close(fig)



def plot_history(history: List[Dict[str, float]], output_path: Path) -> None:
    if not history:
        return
    epochs = [h["epoch"] for h in history]
    # fig, axes = plt.subplots(2, 2, figsize=(10, 7), constrained_layout=True)
    # keys = ["chamfer", "n_rmse", "q_w2", "curve_mse"]
    fig, axes = plt.subplots(3, 2, figsize=(10, 10), constrained_layout=True)
    keys = ["chamfer", "n_rmse", "q_w2", "curve_mse", "tangent_mse"]
    for ax, key in zip(axes.flat, keys):
        ax.plot(epochs, [h[key] for h in history], marker="o", linewidth=1.2)
        ax.set_title(key)
        ax.set_xlabel("epoch")
    axes.flat[-1].axis("off")
    fig.savefig(output_path, dpi=220)
    plt.close(fig)



def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--preset", choices=sorted(PRESETS.keys()), default="triplet")
    parser.add_argument("--sensor-y", type=float, default=0.0)
    parser.add_argument("--sensor-shift", type=float, default=0.0)
    parser.add_argument("--ref-offset", type=float, default=15.0)
    parser.add_argument("--angle-range", type=float, default=18.0)
    parser.add_argument("--n-alpha-train", type=int, default=301)
    parser.add_argument("--n-alpha-eval", type=int, default=4001)
    parser.add_argument("--epochs", type=int, default=400)
    parser.add_argument("--warm-epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--hidden", type=int, default=96)
    parser.add_argument("--layers", type=int, default=8)
    parser.add_argument("--lambda-geom", type=float, default=1.0)
    parser.add_argument("--lambda-q", type=float, default=10.0)
    parser.add_argument("--lambda-n", type=float, default=40.0)
    parser.add_argument("--lambda-range", type=float, default=40.0)
    parser.add_argument("--lambda-id", type=float, default=1e-4)
    parser.add_argument("--lambda-warm", type=float, default=10.0)
    parser.add_argument("--lambda-curve", type=float, default=8.0)
    parser.add_argument("--lambda-tan", type=float, default=4.0)
    parser.add_argument("--selection-curve-weight", type=float, default=8.0)
    parser.add_argument("--selection-n-weight", type=float, default=3.0)
    parser.add_argument("--selection-q-weight", type=float, default=1.0)
    parser.add_argument("--selection-tan-weight", type=float, default=4.0)
    parser.add_argument("--eval-every", type=int, default=25)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--output-dir", type=str, default="outputs/run_v2")
    args = parser.parse_args()

    set_seed(args.seed)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else (args.device if args.device != "auto" else "cpu"))

    dataset = FixedContextDataset(
        preset=args.preset,
        sensor_y=args.sensor_y,
        sensor_shift=args.sensor_shift,
        ref_offset=args.ref_offset,
        angle_range_deg=args.angle_range,
        n_alpha_train=args.n_alpha_train,
        n_alpha_eval=args.n_alpha_eval,
    )

    train = to_device_arrays(dataset.train, device)
    data_eval = to_device_arrays(dataset.eval, device)
    chart = ThinChartTables(dataset.chart_tables, dataset.sensor_y_values, device=device)
    model = AnchoredFlowModel(chart=chart, context_dim=1, n_layers=args.layers, hidden=args.hidden).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)

    x_real = train["real"]
    x_thin = train["thin"]
    q_thin = x_thin[:, 0]
    c = make_context_tensor(train["sensor_y"])
    ctx_ids = train["ctx_ids"]
    spread_np = np.maximum(dataset.train["real"].std(axis=0), 1e-3).astype(np.float32)
    spread = torch.tensor(spread_np, dtype=torch.float32, device=device)

    history: List[Dict[str, float]] = []
    best_metrics: Dict[str, float] | None = None
    best_score = float("inf")
    best_state: Dict[str, torch.Tensor] | None = None
    best_learned: np.ndarray | None = None

    total_epochs = args.warm_epochs + args.epochs
    for epoch in range(total_epochs):
        model.train()
        x_pred, _ = model.forward_from_q(q_thin, c, ctx_ids)
        q_inv, n, _g, _gp, _z = model.inverse_to_chart(x_real, c, ctx_ids)
        qmin, qmax = model.chart.q_range(ctx_ids)

        x_pred_n = x_pred / spread
        x_real_n = x_real / spread
        q_thin_norm = (q_thin - qmin) / (qmax - qmin + 1e-12)
        q_inv_norm = (q_inv - qmin) / (qmax - qmin + 1e-12)

        geom_loss = chamfer_distance(x_pred_n, x_real_n)
        curve_loss = ordered_curve_mse(x_pred_n, x_real_n, k=768)
        tan_loss = ordered_tangent_mse(x_pred_n, x_real_n, k=768)
        q_loss = ((quantile_resample_sorted(q_inv_norm, 256) - quantile_resample_sorted(q_thin_norm, 256)) ** 2).mean()
        n_loss = (n * n).mean() / (spread[1] * spread[1] + 1e-12)
        range_loss = ((torch.relu(qmin - q_inv)) ** 2 + (torch.relu(q_inv - qmax)) ** 2).mean()
        probe = x_thin + 0.01 * torch.randn_like(x_thin)
        id_loss = model.identity_penalty(probe, c)
        warm_loss = ((x_pred_n - x_real_n) ** 2).mean()

        loss = (
            args.lambda_geom * geom_loss
            + args.lambda_curve * curve_loss
            + args.lambda_tan * tan_loss
            + args.lambda_q * q_loss
            + args.lambda_n * n_loss
            + args.lambda_range * range_loss
            + args.lambda_id * id_loss
        )
        phase = "main"
        if epoch < args.warm_epochs:
            loss = loss + args.lambda_warm * warm_loss
            phase = "warm"

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()

        is_eval = ((epoch + 1) % args.eval_every == 0) or (epoch == 0) or (epoch == total_epochs - 1)
        if is_eval:
            metrics, learned_eval = evaluate_model(model, data_eval, spread, epoch + 1, phase)
            hist_row = asdict(metrics)
            history.append(hist_row)
            score = (
                metrics.chamfer
                + args.selection_n_weight * metrics.n_rmse
                + args.selection_q_weight * metrics.q_w2
                + args.selection_curve_weight * metrics.curve_mse
                + args.selection_tan_weight * metrics.tangent_mse
            )
            if score < best_score:
                best_score = score
                best_metrics = hist_row
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                best_learned = learned_eval
            print(
                f"[{phase} {epoch + 1:4d}] chamfer={metrics.chamfer:.6f} "
                f"n_rmse={metrics.n_rmse:.6f} q_w2={metrics.q_w2:.6f} curve_mse={metrics.curve_mse:.6f}"
                f"n_rmse={metrics.n_rmse:.6f} q_w2={metrics.q_w2:.6f} "
                f"curve_mse={metrics.curve_mse:.6f} tan_mse={metrics.tangent_mse:.6f}"
            )

    assert best_state is not None and best_metrics is not None and best_learned is not None
    model.load_state_dict(best_state)
    torch.save({"model": model.state_dict(), "sensor_y": args.sensor_y}, output_dir / "model.pt")

    final_metrics, final_learned = evaluate_model(model, data_eval, spread, total_epochs, "best_reloaded")

    plot_dense_overlay(
        thin=dataset.eval["thin"],
        real=dataset.eval["real"],
        learned=final_learned,
        output_path=output_dir / "dense_overlay.png",
        title=f"{args.preset} | sensorY={args.sensor_y:.3f} | shift={args.sensor_shift:.3f}",
    )
    plot_history(history, output_dir / "history.png")

    with open(output_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "config": vars(args),
                "train_size": int(dataset.train["real"].shape[0]),
                "eval_size": int(dataset.eval["real"].shape[0]),
                "best_metrics_logged": best_metrics,
                "final_metrics_reloaded": asdict(final_metrics),
                "history": history,
            },
            f,
            indent=2,
        )

    with open(output_dir / "summary.txt", "w", encoding="utf-8") as f:
        f.write(
            f"preset={args.preset}\n"
            f"sensor_y={args.sensor_y}\n"
            f"sensor_shift={args.sensor_shift}\n"
            f"train_size={dataset.train['real'].shape[0]}\n"
            f"eval_size={dataset.eval['real'].shape[0]}\n"
            f"best_chamfer={best_metrics['chamfer']:.8f}\n"
            f"best_n_rmse={best_metrics['n_rmse']:.8f}\n"
            f"best_q_w2={best_metrics['q_w2']:.8f}\n"
            f"best_curve_mse={best_metrics['curve_mse']:.8f}\n"
            f"best_tangent_mse={best_metrics['tangent_mse']:.8f}\n"
        )

    print(f"Saved outputs to {output_dir}")


if __name__ == "__main__":
    main()
