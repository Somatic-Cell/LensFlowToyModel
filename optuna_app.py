from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

from train_flow_toy_v2 import (
    FixedContextDataset,
    chamfer_distance,
    evaluate_model,
    ordered_curve_mse,
    ordered_tangent_mse,
    plot_dense_overlay,
    plot_history,
    quantile_resample_sorted,
    set_seed,
    to_device_arrays,
)
from src.flow_model import AnchoredFlowModel, ThinChartTables, make_context_tensor
from src.toy_lens import PRESETS


DEFAULT_STORAGE = "sqlite:///optuna_studies/flow_toy.db"
DEFAULT_STUDY = "lens-flow-toy"


def _import_optuna():
    try:
        import optuna  # type: ignore
    except ImportError as exc:  # pragma: no cover - depends on local env
        raise SystemExit(
            "Optuna is not installed. Run `pip install -r requirements-optuna.txt` first."
        ) from exc
    return optuna


class FlowToyObjective:
    def __init__(
        self,
        preset: str,
        sensor_y: float,
        sensor_shift: float,
        ref_offset: float,
        angle_range: float,
        n_alpha_train: int,
        n_alpha_eval: int,
        total_epochs: int,
        eval_every: int,
        device: torch.device,
        base_seed: int,
        output_root: Path,
        profile: str,
        warm_fraction_min: float,
        warm_fraction_max: float,
        selection_curve_weight: float,
        selection_tan_weight: float,
        selection_n_weight: float,
        selection_q_weight: float,
        keep_trial_artifacts: bool,
    ) -> None:
        self.preset = preset
        self.sensor_y = sensor_y
        self.sensor_shift = sensor_shift
        self.ref_offset = ref_offset
        self.angle_range = angle_range
        self.n_alpha_train = n_alpha_train
        self.n_alpha_eval = n_alpha_eval
        self.total_epochs = total_epochs
        self.eval_every = eval_every
        self.device = device
        self.base_seed = base_seed
        self.output_root = output_root
        self.profile = profile
        self.warm_fraction_min = warm_fraction_min
        self.warm_fraction_max = warm_fraction_max
        self.selection_curve_weight = selection_curve_weight
        self.selection_tan_weight = selection_tan_weight
        self.selection_n_weight = selection_n_weight
        self.selection_q_weight = selection_q_weight
        self.keep_trial_artifacts = keep_trial_artifacts

        self.dataset = FixedContextDataset(
            preset=preset,
            sensor_y=sensor_y,
            sensor_shift=sensor_shift,
            ref_offset=ref_offset,
            angle_range_deg=angle_range,
            n_alpha_train=n_alpha_train,
            n_alpha_eval=n_alpha_eval,
        )
        self.train = to_device_arrays(self.dataset.train, self.device)
        self.data_eval = to_device_arrays(self.dataset.eval, self.device)
        self.spread_np = np.maximum(self.dataset.train["real"].std(axis=0), 1e-3).astype(np.float32)
        self.spread = torch.tensor(self.spread_np, dtype=torch.float32, device=self.device)
        self.chart = ThinChartTables(self.dataset.chart_tables, self.dataset.sensor_y_values, device=self.device)

    def suggest(self, trial: Any) -> Dict[str, float | int]:
        profile = self.profile
        if profile == "quick":
            hidden = trial.suggest_int("hidden", 64, 160, step=32)
            layers = trial.suggest_int("layers", 4, 8, step=2)
            lr = trial.suggest_float("lr", 2e-4, 2e-3, log=True)
            lambda_geom = trial.suggest_float("lambda_geom", 0.5, 3.0, log=True)
            lambda_curve = trial.suggest_float("lambda_curve", 0.5, 20.0, log=True)
            lambda_tan = trial.suggest_float("lambda_tan", 0.1, 10.0, log=True)
            lambda_q = trial.suggest_float("lambda_q", 2.0, 20.0, log=True)
            lambda_n = trial.suggest_float("lambda_n", 10.0, 80.0, log=True)
            lambda_range = trial.suggest_float("lambda_range", 10.0, 80.0, log=True)
            lambda_id = trial.suggest_float("lambda_id", 1e-6, 1e-3, log=True)
            lambda_warm = trial.suggest_float("lambda_warm", 1.0, 20.0, log=True)
        elif profile == "wide":
            hidden = trial.suggest_int("hidden", 64, 256, step=32)
            layers = trial.suggest_int("layers", 4, 14, step=2)
            lr = trial.suggest_float("lr", 1e-4, 5e-3, log=True)
            lambda_geom = trial.suggest_float("lambda_geom", 0.25, 5.0, log=True)
            lambda_curve = trial.suggest_float("lambda_curve", 0.5, 20.0, log=True)
            lambda_tan = trial.suggest_float("lambda_tan", 0.1, 10.0, log=True)
            lambda_q = trial.suggest_float("lambda_q", 1.0, 50.0, log=True)
            lambda_n = trial.suggest_float("lambda_n", 5.0, 120.0, log=True)
            lambda_range = trial.suggest_float("lambda_range", 5.0, 120.0, log=True)
            lambda_id = trial.suggest_float("lambda_id", 1e-7, 1e-2, log=True)
            lambda_warm = trial.suggest_float("lambda_warm", 0.5, 30.0, log=True)
        else:  # standard
            hidden = trial.suggest_int("hidden", 64, 224, step=32)
            layers = trial.suggest_int("layers", 4, 12, step=2)
            lr = trial.suggest_float("lr", 1e-4, 3e-3, log=True)
            lambda_geom = trial.suggest_float("lambda_geom", 0.35, 4.0, log=True)
            lambda_curve = trial.suggest_float("lambda_curve", 0.5, 20.0, log=True)
            lambda_tan = trial.suggest_float("lambda_tan", 0.1, 10.0, log=True)
            lambda_q = trial.suggest_float("lambda_q", 1.0, 35.0, log=True)
            lambda_n = trial.suggest_float("lambda_n", 5.0, 100.0, log=True)
            lambda_range = trial.suggest_float("lambda_range", 5.0, 100.0, log=True)
            lambda_id = trial.suggest_float("lambda_id", 1e-6, 5e-3, log=True)
            lambda_warm = trial.suggest_float("lambda_warm", 0.5, 20.0, log=True)

        warm_frac = trial.suggest_float("warm_fraction", self.warm_fraction_min, self.warm_fraction_max)
        warm_epochs = max(0, min(self.total_epochs - 1, int(round(self.total_epochs * warm_frac))))
        return {
            "hidden": hidden,
            "layers": layers,
            "lr": lr,
            "lambda_geom": lambda_geom,
            "lambda_curve": lambda_curve,
            "lambda_tan": lambda_tan,
            "lambda_q": lambda_q,
            "lambda_n": lambda_n,
            "lambda_range": lambda_range,
            "lambda_id": lambda_id,
            "lambda_warm": lambda_warm,
            "warm_epochs": warm_epochs,
        }

    def _score(self, metrics: Dict[str, float]) -> float:
        return (
            metrics["chamfer"]
            + self.selection_n_weight * metrics["n_rmse"]
            + self.selection_q_weight * metrics["q_w2"]
            + self.selection_curve_weight * metrics["curve_mse"]
            + self.selection_tan_weight * metrics.get("tangent_mse", 0.0)
        )

    def __call__(self, trial: Any) -> float:
        params = self.suggest(trial)
        set_seed(self.base_seed + int(trial.number))

        model = AnchoredFlowModel(
            chart=self.chart,
            context_dim=1,
            n_layers=int(params["layers"]),
            hidden=int(params["hidden"]),
        ).to(self.device)
        optimizer = torch.optim.Adam(model.parameters(), lr=float(params["lr"]))

        x_real = self.train["real"]
        x_thin = self.train["thin"]
        q_thin = x_thin[:, 0]
        c = make_context_tensor(self.train["sensor_y"])
        ctx_ids = self.train["ctx_ids"]

        history: List[Dict[str, float]] = []
        best_metrics: Dict[str, float] | None = None
        best_score = float("inf")
        best_state: Dict[str, torch.Tensor] | None = None
        best_learned: np.ndarray | None = None

        trial_dir = self.output_root / f"trial_{int(trial.number):04d}"
        trial_dir.mkdir(parents=True, exist_ok=True)
        config_path = trial_dir / "trial_config.json"
        with open(config_path, "w", encoding="utf-8") as f:
            json.dump({
                "trial_number": int(trial.number),
                "params": params,
                "preset": self.preset,
                "sensor_y": self.sensor_y,
                "sensor_shift": self.sensor_shift,
                "angle_range": self.angle_range,
                "n_alpha_train": self.n_alpha_train,
                "n_alpha_eval": self.n_alpha_eval,
                "total_epochs": self.total_epochs,
            }, f, indent=2)

        for epoch in range(self.total_epochs):
            model.train()
            x_pred, _ = model.forward_from_q(q_thin, c, ctx_ids)
            q_inv, n, _g, _gp, _z = model.inverse_to_chart(x_real, c, ctx_ids)
            qmin, qmax = model.chart.q_range(ctx_ids)

            x_pred_n = x_pred / self.spread
            x_real_n = x_real / self.spread
            q_thin_norm = (q_thin - qmin) / (qmax - qmin + 1e-12)
            q_inv_norm = (q_inv - qmin) / (qmax - qmin + 1e-12)

            geom_loss = chamfer_distance(x_pred_n, x_real_n)
            curve_loss = ordered_curve_mse(x_pred_n, x_real_n, k=768)
            tan_loss = ordered_tangent_mse(x_pred_n, x_real_n, k=768)
            q_loss = ((quantile_resample_sorted(q_inv_norm, 256) - quantile_resample_sorted(q_thin_norm, 256)) ** 2).mean()
            n_loss = (n * n).mean() / (self.spread[1] * self.spread[1] + 1e-12)
            range_loss = ((torch.relu(qmin - q_inv)) ** 2 + (torch.relu(q_inv - qmax)) ** 2).mean()
            probe = x_thin + 0.01 * torch.randn_like(x_thin)
            id_loss = model.identity_penalty(probe, c)
            warm_loss = ((x_pred_n - x_real_n) ** 2).mean()

            loss = (
                float(params["lambda_geom"]) * geom_loss
                + float(params["lambda_curve"]) * curve_loss
                + float(params["lambda_tan"]) * tan_loss
                + float(params["lambda_q"]) * q_loss
                + float(params["lambda_n"]) * n_loss
                + float(params["lambda_range"]) * range_loss
                + float(params["lambda_id"]) * id_loss
            )
            phase = "main"
            if epoch < int(params["warm_epochs"]):
                loss = loss + float(params["lambda_warm"]) * warm_loss
                phase = "warm"

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()

            is_eval = ((epoch + 1) % self.eval_every == 0) or (epoch == 0) or (epoch == self.total_epochs - 1)
            if not is_eval:
                continue

            metrics, learned_eval = evaluate_model(model, self.data_eval, self.spread, epoch + 1, phase)
            hist_row = asdict(metrics)
            history.append(hist_row)
            score = self._score(hist_row)
            trial.report(score, step=epoch + 1)
            trial.set_user_attr("last_metrics", hist_row)

            if score < best_score:
                best_score = score
                best_metrics = hist_row
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                best_learned = learned_eval

            if trial.should_prune():
                self._save_partial_trial_artifacts(
                    trial_dir=trial_dir,
                    history=history,
                    best_metrics=best_metrics,
                    best_learned=best_learned,
                )
                trial.set_user_attr("trial_dir", str(trial_dir.resolve()))
                raise _import_optuna().TrialPruned()

        if best_state is None or best_metrics is None or best_learned is None:
            raise RuntimeError("Training finished without any evaluation step.")

        model.load_state_dict(best_state)
        final_metrics, final_learned = evaluate_model(model, self.data_eval, self.spread, self.total_epochs, "best_reloaded")
        torch.save({"model": model.state_dict(), "sensor_y": self.sensor_y}, trial_dir / "model.pt")
        plot_dense_overlay(
            thin=self.dataset.eval["thin"],
            real=self.dataset.eval["real"],
            learned=final_learned,
            output_path=trial_dir / "dense_overlay.png",
            title=f"{self.preset} | sensorY={self.sensor_y:.3f} | shift={self.sensor_shift:.3f}",
        )
        plot_history(history, trial_dir / "history.png")

        metrics_payload = {
            "config": {
                **params,
                "preset": self.preset,
                "sensor_y": self.sensor_y,
                "sensor_shift": self.sensor_shift,
                "ref_offset": self.ref_offset,
                "angle_range": self.angle_range,
                "n_alpha_train": self.n_alpha_train,
                "n_alpha_eval": self.n_alpha_eval,
                "total_epochs": self.total_epochs,
                "eval_every": self.eval_every,
            },
            "train_size": int(self.dataset.train["real"].shape[0]),
            "eval_size": int(self.dataset.eval["real"].shape[0]),
            "best_metrics_logged": best_metrics,
            "final_metrics_reloaded": asdict(final_metrics),
            "history": history,
            "objective_score": float(best_score),
        }
        with open(trial_dir / "metrics.json", "w", encoding="utf-8") as f:
            json.dump(metrics_payload, f, indent=2)

        with open(trial_dir / "summary.txt", "w", encoding="utf-8") as f:
            f.write(
                f"trial={trial.number}\n"
                f"objective_score={best_score:.8f}\n"
                f"best_chamfer={best_metrics['chamfer']:.8f}\n"
                f"best_n_rmse={best_metrics['n_rmse']:.8f}\n"
                f"best_q_w2={best_metrics['q_w2']:.8f}\n"
                f"best_curve_mse={best_metrics['curve_mse']:.8f}\n"
            )

        trial.set_user_attr("trial_dir", str(trial_dir.resolve()))
        trial.set_user_attr("best_metrics", best_metrics)
        trial.set_user_attr("objective_score", float(best_score))
        trial.set_user_attr("final_metrics", asdict(final_metrics))

        if not self.keep_trial_artifacts:
            self._cleanup_trial_artifacts_except_summary(trial_dir)

        return float(best_score)

    @staticmethod
    def _cleanup_trial_artifacts_except_summary(trial_dir: Path) -> None:
        keep = {"summary.txt", "metrics.json", "trial_config.json"}
        for item in trial_dir.iterdir():
            if item.name in keep:
                continue
            if item.is_dir():
                shutil.rmtree(item, ignore_errors=True)
            else:
                item.unlink(missing_ok=True)

    def _save_partial_trial_artifacts(
        self,
        trial_dir: Path,
        history: List[Dict[str, float]],
        best_metrics: Dict[str, float] | None,
        best_learned: np.ndarray | None,
    ) -> None:
        if best_learned is not None:
            plot_dense_overlay(
                thin=self.dataset.eval["thin"],
                real=self.dataset.eval["real"],
                learned=best_learned,
                output_path=trial_dir / "dense_overlay_partial.png",
                title=f"partial | {self.preset} | sensorY={self.sensor_y:.3f}",
            )
        plot_history(history, trial_dir / "history_partial.png")
        with open(trial_dir / "metrics_partial.json", "w", encoding="utf-8") as f:
            json.dump({"best_metrics": best_metrics, "history": history}, f, indent=2)



def _resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)



def _build_study(optuna: Any, args: argparse.Namespace) -> Any:
    if args.sampler == "tpe":
        sampler = optuna.samplers.TPESampler(seed=args.seed, multivariate=True, group=True)
    elif args.sampler == "random":
        sampler = optuna.samplers.RandomSampler(seed=args.seed)
    else:
        raise ValueError(f"Unknown sampler: {args.sampler}")

    if args.pruner == "median":
        pruner = optuna.pruners.MedianPruner(n_startup_trials=args.pruner_startup_trials, n_warmup_steps=args.eval_every)
    elif args.pruner == "hyperband":
        pruner = optuna.pruners.HyperbandPruner(min_resource=args.eval_every, max_resource=args.total_epochs)
    elif args.pruner == "none":
        pruner = optuna.pruners.NopPruner()
    else:
        raise ValueError(f"Unknown pruner: {args.pruner}")

    return optuna.create_study(
        study_name=args.study_name,
        storage=args.storage,
        load_if_exists=True,
        direction="minimize",
        sampler=sampler,
        pruner=pruner,
    )



def command_tune(args: argparse.Namespace) -> None:
    optuna = _import_optuna()
    device = _resolve_device(args.device)
    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    Path(args.storage.removeprefix("sqlite:///")) if args.storage.startswith("sqlite:///") else None
    if args.storage.startswith("sqlite:///"):
        db_path = Path(args.storage.removeprefix("sqlite:///"))
        db_path.parent.mkdir(parents=True, exist_ok=True)

    objective = FlowToyObjective(
        preset=args.preset,
        sensor_y=args.sensor_y,
        sensor_shift=args.sensor_shift,
        ref_offset=args.ref_offset,
        angle_range=args.angle_range,
        n_alpha_train=args.n_alpha_train,
        n_alpha_eval=args.n_alpha_eval,
        total_epochs=args.total_epochs,
        eval_every=args.eval_every,
        device=device,
        base_seed=args.seed,
        output_root=output_root,
        profile=args.profile,
        warm_fraction_min=args.warm_fraction_min,
        warm_fraction_max=args.warm_fraction_max,
        selection_curve_weight=args.selection_curve_weight,
        selection_tan_weight=args.selection_tan_weight,
        selection_n_weight=args.selection_n_weight,
        selection_q_weight=args.selection_q_weight,
        keep_trial_artifacts=args.keep_trial_artifacts,
    )

    study = _build_study(optuna, args)
    study.set_user_attr("preset", args.preset)
    study.set_user_attr("sensor_y", args.sensor_y)
    study.set_user_attr("sensor_shift", args.sensor_shift)
    study.set_user_attr("angle_range", args.angle_range)
    study.set_user_attr("ref_offset", args.ref_offset)
    study.set_user_attr("n_alpha_train", args.n_alpha_train)
    study.set_user_attr("n_alpha_eval", args.n_alpha_eval)
    study.set_user_attr("total_epochs", args.total_epochs)
    study.set_user_attr("output_root", str(output_root.resolve()))

    study.optimize(objective, n_trials=args.n_trials, timeout=args.timeout, gc_after_trial=True, show_progress_bar=not args.no_progress_bar)

    best = study.best_trial
    print("\n=== Best Trial ===")
    print(f"study_name: {study.study_name}")
    print(f"number:     {best.number}")
    print(f"value:      {best.value:.8f}")
    print("params:")
    for k, v in best.params.items():
        print(f"  {k}: {v}")
    print("\nDashboard:")
    print(f"  optuna-dashboard {args.storage}")
    print("\nExport summary:")
    print(
        "  python optuna_app.py export"
        f" --storage {args.storage} --study-name {study.study_name}"
        f" --output-dir {output_root / 'study_export'}"
    )



def _safe_json(x: Any) -> Any:
    if isinstance(x, (str, int, float, bool)) or x is None:
        return x
    if isinstance(x, dict):
        return {str(k): _safe_json(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_safe_json(v) for v in x]
    return str(x)



def command_export(args: argparse.Namespace) -> None:
    optuna = _import_optuna()
    study = optuna.load_study(study_name=args.study_name, storage=args.storage)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    trials = [t for t in study.trials if t.value is not None]
    trials_sorted = sorted(trials, key=lambda t: float(t.value))

    leaderboard_csv = output_dir / "leaderboard.csv"
    with open(leaderboard_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["rank", "trial_number", "value", "state", "params_json", "trial_dir"])
        for rank, t in enumerate(trials_sorted, start=1):
            writer.writerow([
                rank,
                t.number,
                float(t.value),
                getattr(t.state, "name", str(t.state)),
                json.dumps(_safe_json(t.params), ensure_ascii=False),
                t.user_attrs.get("trial_dir", ""),
            ])

    best = study.best_trial
    with open(output_dir / "best_trial.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "study_name": study.study_name,
                "best_number": best.number,
                "best_value": float(best.value),
                "params": _safe_json(best.params),
                "user_attrs": _safe_json(best.user_attrs),
                "system_attrs": _safe_json(best.system_attrs),
            },
            f,
            indent=2,
            ensure_ascii=False,
        )

    summary_md = output_dir / "summary.md"
    with open(summary_md, "w", encoding="utf-8") as f:
        f.write(f"# {study.study_name}\n\n")
        f.write(f"- trials: {len(study.trials)}\n")
        # f.write(f"- completed: {sum(1 for t in study.trials if getattr(t.state, "name", str(t.state)) == 'TrialState.COMPLETE')}\n")
        # f.write(f"- pruned: {sum(1 for t in study.trials if getattr(t.state, "name", str(t.state)) == 'TrialState.PRUNED')}\n")
        completed_count = sum(
            1 for t in study.trials
            if getattr(t.state, 'name', str(t.state)) in ('COMPLETE', 'TrialState.COMPLETE')
        )
        f.write(f"- completed: {completed_count}\n")

        pruned_count = sum(
            1 for t in study.trials
            if getattr(t.state, 'name', str(t.state)) in ('PRUNED', 'TrialState.PRUNED')
        )
        f.write(f"- pruned: {pruned_count}\n")
        f.write(f"- best trial: {best.number}\n")
        f.write(f"- best value: {float(best.value):.8f}\n\n")
        f.write("## Best params\n\n")
        for k, v in best.params.items():
            f.write(f"- `{k}`: `{v}`\n")
        trial_dir = best.user_attrs.get("trial_dir")
        if trial_dir:
            f.write(f"\nArtifacts: `{trial_dir}`\n")

    created_plots: List[str] = []
    try:
        from optuna.visualization import plot_optimization_history, plot_param_importances, plot_parallel_coordinate  # type: ignore

        figs = {
            "optimization_history.html": plot_optimization_history(study),
            "param_importances.html": plot_param_importances(study),
            "parallel_coordinate.html": plot_parallel_coordinate(study),
        }
        for name, fig in figs.items():
            fig.write_html(str(output_dir / name), include_plotlyjs="cdn")
            created_plots.append(name)
    except Exception as exc:  # pragma: no cover - optional dependency
        with open(output_dir / "plots_note.txt", "w", encoding="utf-8") as f:
            f.write(
                "Interactive Optuna plots were not exported. "
                f"Reason: {exc}\n"
                "Install plotly if you want HTML plots in addition to Optuna Dashboard.\n"
            )

    print(f"Exported study summary to {output_dir}")
    if created_plots:
        print("Created plots:")
        for name in created_plots:
            print(f"  - {name}")



def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Optuna app for lens_flow_toy_v2 hyperparameter search")
    sub = parser.add_subparsers(dest="command", required=True)

    tune = sub.add_parser("tune", help="run or resume an Optuna study")
    tune.add_argument("--preset", choices=sorted(PRESETS.keys()), default="triplet")
    tune.add_argument("--sensor-y", type=float, default=0.0)
    tune.add_argument("--sensor-shift", type=float, default=0.0)
    tune.add_argument("--ref-offset", type=float, default=15.0)
    tune.add_argument("--angle-range", type=float, default=18.0)
    tune.add_argument("--n-alpha-train", type=int, default=301)
    tune.add_argument("--n-alpha-eval", type=int, default=4001)
    tune.add_argument("--total-epochs", type=int, default=240)
    tune.add_argument("--eval-every", type=int, default=20)
    tune.add_argument("--n-trials", type=int, default=40)
    tune.add_argument("--timeout", type=int, default=None)
    tune.add_argument("--seed", type=int, default=0)
    tune.add_argument("--device", type=str, default="auto")
    tune.add_argument("--profile", choices=["quick", "standard", "wide"], default="standard")
    tune.add_argument("--warm-fraction-min", type=float, default=0.05)
    tune.add_argument("--warm-fraction-max", type=float, default=0.35)
    tune.add_argument("--storage", type=str, default=DEFAULT_STORAGE)
    tune.add_argument("--study-name", type=str, default=DEFAULT_STUDY)
    tune.add_argument("--output-root", type=str, default="optuna_trials")
    tune.add_argument("--sampler", choices=["tpe", "random"], default="tpe")
    tune.add_argument("--pruner", choices=["median", "hyperband", "none"], default="median")
    tune.add_argument("--pruner-startup-trials", type=int, default=8)
    tune.add_argument("--selection-curve-weight", type=float, default=8.0)
    tune.add_argument("--selection-tan-weight", type=float, default=4.0)
    tune.add_argument("--selection-n-weight", type=float, default=3.0)
    tune.add_argument("--selection-q-weight", type=float, default=1.0)
    tune.add_argument("--keep-trial-artifacts", action="store_true")
    tune.add_argument("--no-progress-bar", action="store_true")
    tune.set_defaults(func=command_tune)

    export = sub.add_parser("export", help="export leaderboard and best-trial summary")
    export.add_argument("--storage", type=str, default=DEFAULT_STORAGE)
    export.add_argument("--study-name", type=str, default=DEFAULT_STUDY)
    export.add_argument("--output-dir", type=str, default="optuna_trials/study_export")
    export.set_defaults(func=command_export)

    return parser



def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
