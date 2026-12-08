"""Leakage-safe training entry point for the revised MSDER model.

Important experimental choices implemented here:

1. ``model.py`` is the only model definition (the former duplicated model in
   train.py has been removed).
2. One model is jointly trained on several forecast horizons, so horizon
   conditioning is identifiable rather than a constant bias.
3. Data are split chronologically into train/validation/test sets; the scaler
   is fitted on training rows only and windows cannot cross time gaps.
4. A single pre-declared score (mean validation MSE across horizons) chooses
   one checkpoint.  MSE and MAE are then reported from that same checkpoint.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch import Tensor, nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, TensorDataset

try:
    from .config import Config
    from .model import MSDERNet
except ImportError:
    from config import Config
    from model import MSDERNet


WEATHER_COLUMNS = ("TMP", "DEW", "WND_RATE", "SLP")
REQUIRED_COLUMNS = (
    "DATE",
    "MASK",
    "TMP",
    "DEW",
    "WND_RATE",
    "WND_ANGLE",
    "SLP",
)


def set_reproducibility(seed: int) -> None:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)


def seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def build_cyclic_time_features(dt_series: pd.Series) -> np.ndarray:
    dt = pd.to_datetime(dt_series)
    hour = dt.dt.hour.to_numpy()
    day_of_week = dt.dt.dayofweek.to_numpy()
    day_of_year = dt.dt.dayofyear.to_numpy()
    return np.stack(
        (
            np.sin(2 * np.pi * hour / 24.0),
            np.cos(2 * np.pi * hour / 24.0),
            np.sin(2 * np.pi * day_of_week / 7.0),
            np.cos(2 * np.pi * day_of_week / 7.0),
            np.sin(2 * np.pi * day_of_year / 366.0),
            np.cos(2 * np.pi * day_of_year / 366.0),
        ),
        axis=-1,
    ).astype(np.float32)


def infer_continuous_segments(timestamps: pd.Series) -> Tuple[np.ndarray, pd.Timedelta]:
    """Assign a segment id; a new id begins after any non-modal time step."""
    differences = timestamps.diff()
    valid_differences = differences.iloc[1:]
    if valid_differences.empty:
        raise ValueError("At least two valid observations are required.")
    modes = valid_differences.mode()
    expected = modes.iloc[0] if not modes.empty else valid_differences.median()
    if pd.isna(expected) or expected <= pd.Timedelta(0):
        raise ValueError("Could not infer a positive sampling interval from DATE.")
    discontinuity = differences.ne(expected).to_numpy()
    discontinuity[0] = False
    return np.cumsum(discontinuity, dtype=np.int64), expected


def _window_arrays(
    history_features: np.ndarray,
    target_scaled: np.ndarray,
    future_time_features: np.ndarray,
    external_features: np.ndarray,
    segment_ids: np.ndarray,
    timestamps: np.ndarray,
    *,
    seq_len: int,
    max_pred_len: int,
    target_start: int,
    target_end: int,
    stride: int,
) -> Tuple[Tuple[np.ndarray, ...], Dict[str, Any]]:
    """Build windows whose targets stay in one split and one continuous segment."""
    x_values: List[np.ndarray] = []
    y_values: List[np.ndarray] = []
    time_values: List[np.ndarray] = []
    external_values: List[np.ndarray] = []
    origins: List[str] = []
    skipped_discontinuities = 0

    first_history = max(0, target_start - seq_len)
    final_history_exclusive = target_end - seq_len - max_pred_len + 1
    for history_start in range(first_history, max(first_history, final_history_exclusive), stride):
        forecast_start = history_start + seq_len
        forecast_end = forecast_start + max_pred_len
        if forecast_start < target_start or forecast_end > target_end:
            continue
        if segment_ids[history_start:forecast_end].min() != segment_ids[
            history_start:forecast_end
        ].max():
            skipped_discontinuities += 1
            continue
        x_values.append(history_features[history_start:forecast_start])
        y_values.append(target_scaled[forecast_start:forecast_end])
        time_values.append(future_time_features[forecast_start:forecast_end])
        external_values.append(external_features[forecast_start])
        origins.append(str(timestamps[forecast_start]))

    if not x_values:
        raise ValueError(
            "No valid windows were produced. Check split length, seq_len, "
            "max_pred_len, and time discontinuities."
        )
    arrays = (
        np.asarray(x_values, dtype=np.float32),
        np.asarray(y_values, dtype=np.float32),
        np.asarray(time_values, dtype=np.float32),
        np.asarray(external_values, dtype=np.float32),
    )
    metadata = {
        "num_windows": len(x_values),
        "skipped_discontinuous_windows": skipped_discontinuities,
        "first_forecast_origin": origins[0],
        "last_forecast_origin": origins[-1],
    }
    return arrays, metadata


def load_weather_data(
    data_path: Path, config: Config, use_location: bool
) -> Tuple[
    Mapping[str, Tuple[np.ndarray, ...]],
    StandardScaler,
    Dict[str, Any],
]:
    df = pd.read_csv(data_path)
    missing = sorted(set(REQUIRED_COLUMNS) - set(df.columns))
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    original_rows = len(df)
    df = df.loc[df["MASK"].astype(str) == "[1 1 1 1 1]"].copy()
    df["DATE"] = pd.to_datetime(df["DATE"], errors="coerce")
    df = df.dropna(subset=["DATE", *WEATHER_COLUMNS, "WND_ANGLE"])
    df = df.sort_values("DATE").drop_duplicates("DATE", keep="last").reset_index(drop=True)
    if len(df) < config.seq_len + config.max_pred_len + 3:
        raise ValueError("The filtered data set is too short for the requested windows.")

    segment_ids, expected_interval = infer_continuous_segments(df["DATE"])
    angle_radians = np.deg2rad(df["WND_ANGLE"].to_numpy(dtype=np.float32))
    weather_core = df.loc[:, WEATHER_COLUMNS].to_numpy(dtype=np.float32)
    weather = np.concatenate(
        (
            weather_core,
            np.sin(angle_radians)[:, None],
            np.cos(angle_radians)[:, None],
        ),
        axis=-1,
    ).astype(np.float32)
    if not np.isfinite(weather).all():
        bad = int((~np.isfinite(weather)).any(axis=1).sum())
        raise ValueError(f"Weather features contain NaN/Inf in {bad} filtered rows.")
    time_features = build_cyclic_time_features(df["DATE"])

    if use_location:
        for column in ("LONGITUDE", "LATITUDE"):
            if column not in df:
                raise ValueError(f"--use-location requires the {column} column.")
        external = np.stack(
            (
                df["LONGITUDE"].to_numpy(dtype=np.float32) / 180.0,
                df["LATITUDE"].to_numpy(dtype=np.float32) / 90.0,
            ),
            axis=-1,
        )
    else:
        external = np.zeros((len(df), 0), dtype=np.float32)
    if not np.isfinite(external).all():
        bad = int((~np.isfinite(external)).any(axis=1).sum())
        raise ValueError(f"External features contain NaN/Inf in {bad} filtered rows.")

    total = len(df)
    train_end = int(total * config.train_ratio)
    validation_end = int(total * (config.train_ratio + config.val_ratio))
    if train_end <= config.seq_len + config.max_pred_len:
        raise ValueError("The training split is too short for the configured windows.")

    scaler = StandardScaler()
    scaler.fit(weather[:train_end])
    weather_scaled = scaler.transform(weather).astype(np.float32)
    history_features = np.concatenate((weather_scaled, time_features), axis=-1)
    if not 0 <= config.target_index < weather_scaled.shape[1]:
        raise ValueError(
            "For this WEATHER-5K loader, target_index must select one of the "
            f"{weather_scaled.shape[1]} weather variables."
        )
    if history_features.shape[1] != config.enc_in:
        raise ValueError(
            f"Loaded {history_features.shape[1]} history features but config.enc_in="
            f"{config.enc_in}."
        )
    if time_features.shape[1] != config.future_time_dim:
        raise ValueError(
            f"Loaded {time_features.shape[1]} time features but "
            f"config.future_time_dim={config.future_time_dim}."
        )
    if external.shape[1] != config.external_dim:
        raise ValueError(
            f"Loaded {external.shape[1]} external features but config.external_dim="
            f"{config.external_dim}."
        )
    target_scaled = weather_scaled[:, config.target_index : config.target_index + 1]
    timestamps = df["DATE"].to_numpy()

    split_bounds = {
        "train": (0, train_end, config.train_stride),
        "validation": (train_end, validation_end, config.eval_stride),
        "test": (validation_end, total, config.eval_stride),
    }
    datasets: Dict[str, Tuple[np.ndarray, ...]] = {}
    window_metadata: Dict[str, Any] = {}
    for split, (start, end, stride) in split_bounds.items():
        arrays, split_meta = _window_arrays(
            history_features,
            target_scaled,
            time_features,
            external,
            segment_ids,
            timestamps,
            seq_len=config.seq_len,
            max_pred_len=config.max_pred_len,
            target_start=start,
            target_end=end,
            stride=stride,
        )
        datasets[split] = arrays
        window_metadata[split] = split_meta

    metadata = {
        "data_path": str(data_path.resolve()),
        "original_rows": original_rows,
        "valid_unique_rows": total,
        "expected_interval": str(expected_interval),
        "num_continuous_segments": int(segment_ids.max()) + 1,
        "train_end_index": train_end,
        "validation_end_index": validation_end,
        "test_end_index": total,
        "windows": window_metadata,
    }
    return datasets, scaler, metadata


def make_loader(
    arrays: Tuple[np.ndarray, ...],
    batch_size: int,
    shuffle: bool,
    config: Config,
    generator: torch.Generator,
    pin_memory: bool,
) -> DataLoader:
    dataset = TensorDataset(*(torch.from_numpy(array) for array in arrays))
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=config.num_workers,
        pin_memory=pin_memory,
        worker_init_fn=seed_worker if config.num_workers else None,
        generator=generator,
        persistent_workers=config.num_workers > 0,
        drop_last=False,
    )


def _move_batch(
    batch: Sequence[Tensor], device: torch.device
) -> Tuple[Tensor, Tensor, Tensor, Optional[Tensor]]:
    history, target, future_time, external = (
        value.to(device, non_blocking=True) for value in batch
    )
    external_or_none = external if external.size(-1) else None
    return history, target, future_time, external_or_none


def _forecast_loss(prediction: Tensor, target: Tensor, config: Config) -> Tensor:
    return config.mse_weight * nn.functional.mse_loss(
        prediction, target
    ) + config.mae_weight * nn.functional.l1_loss(prediction, target)


def train_one_epoch(
    model: MSDERNet,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    config: Config,
    epoch: int,
) -> Dict[str, Any]:
    model.train()
    horizon_order = list(config.train_horizons)
    random.Random(config.seed + epoch).shuffle(horizon_order)
    total_loss = 0.0
    total_forecast_loss = 0.0
    total_kernel_loss = 0.0
    total_balance_loss = 0.0
    total_grad_norm = 0.0
    total_samples = 0
    reconstruction_max = 0.0
    kernel_sum_max = 0.0
    violation_sum = 0.0
    horizon_statistics: Dict[int, Dict[str, Any]] = {
        horizon: {
            "samples": 0,
            "leak": torch.zeros(len(model.scales), dtype=torch.float64),
            "retention": torch.zeros(len(model.scales), dtype=torch.float64),
            "bandwidth": torch.zeros(
                len(model.config.kernel_sizes), dtype=torch.float64
            ),
            "kernel_entropy": torch.zeros(
                len(model.config.kernel_sizes), dtype=torch.float64
            ),
            "router_load": torch.zeros(len(model.scales), dtype=torch.float64),
            "router_entropy": 0.0,
        }
        for horizon in config.train_horizons
    }

    for step, batch in enumerate(loader):
        history, target, future_time, external = _move_batch(batch, device)
        horizon = horizon_order[step % len(horizon_order)]
        target = target[:, :horizon]
        future_time = future_time[:, :horizon]

        optimizer.zero_grad(set_to_none=True)
        prediction, auxiliary = model(
            history,
            future_time,
            external,
            forecast_horizon=horizon,
            return_aux=True,
        )
        forecast_loss = _forecast_loss(prediction, target, config)
        kernel_loss = auxiliary["kernel_regularization"]
        balance_loss = auxiliary["load_balance"]
        loss = forecast_loss + config.lambda_kernel * kernel_loss
        if config.variant == "enhanced":
            loss = loss + config.lambda_load_balance * balance_loss
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite training loss encountered.")
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
        optimizer.step()

        batch_size = history.size(0)
        total_loss += float(loss.detach()) * batch_size
        total_forecast_loss += float(forecast_loss.detach()) * batch_size
        total_kernel_loss += float(kernel_loss.detach()) * batch_size
        total_balance_loss += float(balance_loss.detach()) * batch_size
        total_grad_norm += float(grad_norm.detach()) * batch_size
        total_samples += batch_size
        reconstruction_max = max(
            reconstruction_max, float(auxiliary["reconstruction_max_error"].detach())
        )
        kernel_sum_max = max(
            kernel_sum_max, float(auxiliary["kernel_sum_max_error"].detach())
        )
        violation_sum += float(auxiliary["memory_order_violation"].detach()) * batch_size

        stats = horizon_statistics[horizon]
        stats["samples"] += batch_size
        stats["leak"] += (
            auxiliary["leak_rates"].mean(dim=(0, 1)).cpu().double() * batch_size
        )
        stats["retention"] += (
            auxiliary["memory_retention_bounds"].mean(dim=(0, 1)).cpu().double()
            * batch_size
        )
        stats["bandwidth"] += (
            auxiliary["cumulative_bandwidths"].mean(dim=(0, 2)).cpu().double()
            * batch_size
        )
        stats["kernel_entropy"] += (
            auxiliary["kernel_normalized_entropy"].mean(dim=0).cpu().double()
            * batch_size
        )
        if auxiliary["router_load"] is not None:
            stats["router_load"] += auxiliary["router_load"].cpu().double() * batch_size
            stats["router_entropy"] += (
                float(auxiliary["router_entropy"]) * batch_size
            )

    horizon_diagnostics: Dict[str, Any] = {}
    for horizon, stats in horizon_statistics.items():
        samples = int(stats["samples"])
        if samples == 0:
            continue
        values: Dict[str, Any] = {
            "mean_leak_rates": (stats["leak"] / samples).tolist(),
            "mean_memory_retention_bounds": (
                stats["retention"] / samples
            ).tolist(),
            "mean_cumulative_filter_bandwidths": (
                stats["bandwidth"] / samples
            ).tolist(),
            "mean_kernel_normalized_entropy": (
                stats["kernel_entropy"] / samples
            ).tolist(),
        }
        if config.variant == "enhanced":
            values["router_load"] = (stats["router_load"] / samples).tolist()
            values["router_entropy"] = stats["router_entropy"] / samples
        horizon_diagnostics[str(horizon)] = values

    return {
        "loss": total_loss / total_samples,
        "forecast_loss": total_forecast_loss / total_samples,
        "kernel_regularization": total_kernel_loss / total_samples,
        "load_balance": total_balance_loss / total_samples,
        "gradient_norm_before_clipping": total_grad_norm / total_samples,
        "memory_order_violation": violation_sum / total_samples,
        "max_latent_reconstruction_error": reconstruction_max,
        "max_kernel_sum_error": kernel_sum_max,
        "horizon_diagnostics": horizon_diagnostics,
    }


@torch.inference_mode()
def evaluate_horizon(
    model: MSDERNet,
    loader: DataLoader,
    device: torch.device,
    horizon: int,
    target_mean: float,
    target_scale: float,
) -> Dict[str, Any]:
    model.eval()
    squared_error = 0.0
    absolute_error = 0.0
    physical_squared_error = 0.0
    physical_absolute_error = 0.0
    count = 0
    scale_count = 0
    bandwidth_count = 0
    leak_sum = torch.zeros(len(model.scales), dtype=torch.float64)
    retention_sum = torch.zeros(len(model.scales), dtype=torch.float64)
    bandwidth_sum = torch.zeros(
        len(model.config.kernel_sizes), dtype=torch.float64
    )
    kernel_entropy_sum = torch.zeros(
        len(model.config.kernel_sizes), dtype=torch.float64
    )
    entropy_count = 0
    router_load_sum = torch.zeros(len(model.scales), dtype=torch.float64)
    router_entropy_sum = 0.0
    router_count = 0
    reconstruction_max = 0.0
    kernel_sum_max = 0.0
    for batch in loader:
        history, target, future_time, external = _move_batch(batch, device)
        target = target[:, :horizon]
        prediction, auxiliary = model(
            history,
            future_time[:, :horizon],
            external,
            forecast_horizon=horizon,
            return_aux=True,
        )
        error = prediction - target
        squared_error += float(error.square().sum())
        absolute_error += float(error.abs().sum())
        physical_error = error * target_scale
        physical_squared_error += float(physical_error.square().sum())
        physical_absolute_error += float(physical_error.abs().sum())
        count += target.numel()
        leak = auxiliary["leak_rates"].cpu().double()
        retention = auxiliary["memory_retention_bounds"].cpu().double()
        leak_sum += leak.sum(dim=(0, 1))
        retention_sum += retention.sum(dim=(0, 1))
        scale_count += leak.size(0) * leak.size(1)
        bandwidth = auxiliary["cumulative_bandwidths"].cpu().double()
        bandwidth_sum += bandwidth.sum(dim=(0, 2))
        bandwidth_count += bandwidth.size(0) * bandwidth.size(2)
        kernel_entropy = auxiliary["kernel_normalized_entropy"].cpu().double()
        kernel_entropy_sum += kernel_entropy.sum(dim=0)
        entropy_count += kernel_entropy.size(0)
        reconstruction_max = max(
            reconstruction_max, float(auxiliary["reconstruction_max_error"])
        )
        kernel_sum_max = max(
            kernel_sum_max, float(auxiliary["kernel_sum_max_error"])
        )
        if auxiliary["router_load"] is not None:
            weight = leak.size(0) * leak.size(1)
            router_load_sum += auxiliary["router_load"].cpu().double() * weight
            router_entropy_sum += float(auxiliary["router_entropy"]) * weight
            router_count += weight
    if count == 0:
        raise ValueError("Evaluation loader contains no target values.")
    mse = squared_error / count
    mechanism_diagnostics: Dict[str, Any] = {
        "mean_leak_rates": (leak_sum / scale_count).tolist(),
        "mean_memory_retention_bounds": (retention_sum / scale_count).tolist(),
        "mean_cumulative_filter_bandwidths": (
            bandwidth_sum / bandwidth_count
        ).tolist(),
        "mean_kernel_normalized_entropy": (
            kernel_entropy_sum / entropy_count
        ).tolist(),
        "max_latent_reconstruction_error": reconstruction_max,
        "max_kernel_sum_error": kernel_sum_max,
    }
    if router_count:
        mechanism_diagnostics["router_load"] = (
            router_load_sum / router_count
        ).tolist()
        mechanism_diagnostics["router_entropy"] = router_entropy_sum / router_count
    return {
        "standardized_mse": mse,
        "standardized_mae": absolute_error / count,
        "physical_rmse": math.sqrt(physical_squared_error / count),
        "physical_mae": physical_absolute_error / count,
        "num_values": float(count),
        "target_mean": target_mean,
        "target_scale": target_scale,
        "mechanism_diagnostics": mechanism_diagnostics,
    }


def evaluate_all_horizons(
    model: MSDERNet,
    loader: DataLoader,
    device: torch.device,
    horizons: Iterable[int],
    scaler: StandardScaler,
    target_index: int,
) -> Dict[int, Dict[str, Any]]:
    return {
        int(horizon): evaluate_horizon(
            model,
            loader,
            device,
            int(horizon),
            float(scaler.mean_[target_index]),
            float(scaler.scale_[target_index]),
        )
        for horizon in horizons
    }


def selection_score(metrics: Mapping[int, Mapping[str, Any]]) -> float:
    """The one checkpoint-selection rule used throughout the experiment."""
    return float(np.mean([value["standardized_mse"] for value in metrics.values()]))


def _rng_state(loader_generator: torch.Generator) -> Dict[str, Any]:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "loader_generator": loader_generator.get_state(),
    }


def _save_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def fit(
    model: MSDERNet,
    train_loader: DataLoader,
    validation_loader: DataLoader,
    scaler: StandardScaler,
    config: Config,
    device: torch.device,
    output_dir: Path,
    split_metadata: Dict[str, Any],
    loader_generator: torch.Generator,
) -> Tuple[Path, List[Dict[str, Any]]]:
    optimizer = AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)
    checkpoint_path = output_dir / "best.pt"
    best_score = math.inf
    stale_epochs = 0
    history: List[Dict[str, Any]] = []

    for epoch in range(config.epochs):
        train_metrics = train_one_epoch(
            model, train_loader, optimizer, device, config, epoch
        )
        validation_metrics = evaluate_all_horizons(
            model,
            validation_loader,
            device,
            config.train_horizons,
            scaler,
            config.target_index,
        )
        score = selection_score(validation_metrics)
        scheduler.step(score)
        row: Dict[str, Any] = {
            "epoch": epoch + 1,
            "learning_rate": optimizer.param_groups[0]["lr"],
            "selection_score": score,
            **{f"train_{key}": value for key, value in train_metrics.items()},
        }
        for horizon, values in validation_metrics.items():
            for key, value in values.items():
                row[f"validation_h{horizon}_{key}"] = value
        history.append(row)

        alpha_summary = {
            str(horizon): [
                round(value, 4)
                for value in values["mechanism_diagnostics"]["mean_leak_rates"]
            ]
            for horizon, values in validation_metrics.items()
        }
        print(
            f"epoch={epoch + 1:03d} "
            f"train={train_metrics['forecast_loss']:.6f} "
            f"val_mean_mse={score:.6f} "
            f"latent_recon_max={train_metrics['max_latent_reconstruction_error']:.2e} "
            f"validation_alpha_by_horizon={alpha_summary}"
        )

        if score < best_score:
            best_score = score
            stale_epochs = 0
            checkpoint = {
                "schema_version": 2,
                "epoch": epoch + 1,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "scheduler_state": scheduler.state_dict(),
                "selection_rule": "mean validation standardized_mse across horizons",
                "selection_score": score,
                "validation_metrics": validation_metrics,
                "config": asdict(config),
                "data_split": split_metadata,
                "feature_scaler_mean": scaler.mean_.tolist(),
                "feature_scaler_scale": scaler.scale_.tolist(),
                "seeds": {
                    "model_and_data_seed": config.seed,
                    "reservoir_seed": config.reservoir_seed,
                },
                "rng_state": _rng_state(loader_generator),
            }
            temporary = output_dir / "best.pt.tmp"
            torch.save(checkpoint, temporary)
            os.replace(temporary, checkpoint_path)
        else:
            stale_epochs += 1
            if stale_epochs >= config.patience:
                print(f"early stopping after {epoch + 1} epochs")
                break

        pd.DataFrame(history).to_csv(output_dir / "history.csv", index=False)
        _save_json(output_dir / "history.json", history)

    pd.DataFrame(history).to_csv(output_dir / "history.csv", index=False)
    _save_json(output_dir / "history.json", history)
    if not checkpoint_path.exists():
        raise RuntimeError("Training ended without creating a checkpoint.")
    return checkpoint_path, history


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--variant", choices=("core", "enhanced"), default="core")
    parser.add_argument("--train-horizons", type=int, nargs="+", default=(24, 48, 96))
    parser.add_argument("--seq-len", type=int, default=96)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--reservoir-seed", type=int, default=2026)
    parser.add_argument("--top-k", type=int, default=2)
    parser.add_argument("--use-location", action="store_true")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow known run artifacts in a non-empty output directory to be replaced.",
    )
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def main() -> None:
    args = parse_arguments()
    horizons = tuple(sorted(set(args.train_horizons)))
    config = Config(
        seq_len=args.seq_len,
        max_pred_len=max(horizons),
        train_horizons=horizons,
        enc_in=12,  # six weather variables + six cyclic time variables
        future_time_dim=6,
        external_dim=2 if args.use_location else 0,
        variant=args.variant,
        top_k=args.top_k,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        seed=args.seed,
        reservoir_seed=args.reservoir_seed,
    ).validate()
    set_reproducibility(config.seed)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")

    if args.output_dir is None:
        horizon_label = "-".join(map(str, config.train_horizons))
        config_digest = hashlib.sha256(
            json.dumps(asdict(config), sort_keys=True).encode("utf-8")
        ).hexdigest()[:10]
        output_dir = (
            Path("runs")
            / args.data_path.stem
            / config.variant
            / f"horizons_{horizon_label}"
            / f"seed_{config.seed}_rseed_{config.reservoir_seed}"
            / f"cfg_{config_digest}"
        )
    else:
        output_dir = args.output_dir
    if output_dir.exists() and any(output_dir.iterdir()) and not args.overwrite:
        raise FileExistsError(
            f"Output directory is not empty: {output_dir}. "
            "Choose another directory or pass --overwrite explicitly."
        )
    output_dir.mkdir(parents=True, exist_ok=True)

    datasets, scaler, split_metadata = load_weather_data(
        args.data_path, config, args.use_location
    )
    train_generator = torch.Generator().manual_seed(config.seed)
    validation_generator = torch.Generator().manual_seed(config.seed + 1)
    test_generator = torch.Generator().manual_seed(config.seed + 2)
    pin_memory = device.type == "cuda"
    train_loader = make_loader(
        datasets["train"],
        config.batch_size,
        True,
        config,
        train_generator,
        pin_memory,
    )
    validation_loader = make_loader(
        datasets["validation"],
        config.batch_size,
        False,
        config,
        validation_generator,
        pin_memory,
    )
    test_loader = make_loader(
        datasets["test"],
        config.batch_size,
        False,
        config,
        test_generator,
        pin_memory,
    )

    _save_json(output_dir / "config.json", asdict(config))
    _save_json(output_dir / "data_split.json", split_metadata)
    model = MSDERNet(config).to(device)
    print(
        f"variant={config.variant} device={device} "
        f"trainable_parameters={sum(p.numel() for p in model.parameters() if p.requires_grad):,}"
    )
    checkpoint_path, _ = fit(
        model,
        train_loader,
        validation_loader,
        scaler,
        config,
        device,
        output_dir,
        split_metadata,
        train_generator,
    )

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state"])
    test_metrics = evaluate_all_horizons(
        model,
        test_loader,
        device,
        config.train_horizons,
        scaler,
        config.target_index,
    )
    final_report = {
        "checkpoint": str(checkpoint_path.resolve()),
        "selected_epoch": checkpoint["epoch"],
        "selection_score": checkpoint["selection_score"],
        "validation_metrics": checkpoint["validation_metrics"],
        "test_metrics": test_metrics,
    }
    _save_json(output_dir / "metrics.json", final_report)
    print(json.dumps(final_report["test_metrics"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
