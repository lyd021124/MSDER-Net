"""Configuration for the revised multi-scale reservoir forecasting model."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, Tuple


@dataclass
class Config:
    # Data and forecasting setup.
    seq_len: int = 96
    max_pred_len: int = 96
    train_horizons: Tuple[int, ...] = (24, 48, 96)
    enc_in: int = 12
    target_index: int = 0
    target_dim: int = 1  # Number of contiguous weather channels to forecast.
    future_time_dim: int = 6
    external_dim: int = 0

    # Shared latent representation.
    d_model: int = 96
    n_heads: int = 4
    transformer_layers: int = 1
    ffn_dim: int = 192
    dropout: float = 0.10

    # Innovation 1: reconstructive dynamic multi-scale filter bank.
    kernel_sizes: Tuple[int, ...] = (3, 7, 25)
    filter_hidden: int = 64
    filter_offset_scale: float = 0.50
    kernel_entropy_floor: float = 0.35

    # Innovation 2: scale-memory coupled fixed reservoirs.
    reservoir_size: int = 64
    # Upper bounds on the recurrent matrices' operator (spectral) norms.
    # This is deliberately not called an eigenvalue spectral radius.
    reservoir_norm_bounds: Tuple[float, ...] = (0.80, 0.85, 0.90, 0.93)
    input_scales: Tuple[float, ...] = (0.08, 0.08, 0.08, 0.08)
    connectivities: Tuple[float, ...] = (0.15, 0.15, 0.12, 0.10)
    alpha_min: float = 0.05
    alpha_max: float = 0.95
    min_scale_gap: float = 0.05
    horizon_reference: int = 96
    reservoir_seed: int = 2026

    # "core" = innovations 1+2; "enhanced" additionally enables innovation 3.
    variant: str = "core"
    top_k: int = 2
    router_hidden: int = 64

    # Optimisation.
    epochs: int = 30
    batch_size: int = 64
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    grad_clip: float = 1.0
    mse_weight: float = 0.60
    mae_weight: float = 0.40
    lambda_kernel: float = 1e-4
    lambda_load_balance: float = 1e-2
    patience: int = 8
    num_workers: int = 0
    train_stride: int = 4
    eval_stride: int = 1
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    seed: int = 2026

    def validate(self) -> "Config":
        if self.variant not in {"core", "enhanced"}:
            raise ValueError("variant must be either 'core' or 'enhanced'.")
        if self.seq_len <= 0 or self.max_pred_len <= 0:
            raise ValueError("seq_len and max_pred_len must be positive.")
        if not self.train_horizons:
            raise ValueError("train_horizons cannot be empty.")
        if any(h <= 0 or h > self.max_pred_len for h in self.train_horizons):
            raise ValueError("Every training horizon must be in [1, max_pred_len].")
        if max(self.train_horizons) != self.max_pred_len:
            raise ValueError(
                "max_pred_len must equal max(train_horizons), otherwise part of the "
                "shared forecast head is never trained."
            )
        if tuple(sorted(set(self.train_horizons))) != tuple(self.train_horizons):
            raise ValueError("train_horizons must be strictly increasing and unique.")
        if self.d_model <= 0 or self.n_heads <= 0 or self.ffn_dim <= 0:
            raise ValueError("d_model, n_heads, and ffn_dim must be positive.")
        if self.filter_hidden <= 0 or self.router_hidden <= 0:
            raise ValueError("filter_hidden and router_hidden must be positive.")
        if self.d_model % self.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads.")
        if not self.kernel_sizes:
            raise ValueError("At least one filter kernel is required.")
        if any(k <= 1 or k % 2 == 0 for k in self.kernel_sizes):
            raise ValueError("All kernel sizes must be odd integers greater than one.")
        if any(
            right <= left
            for left, right in zip(self.kernel_sizes, self.kernel_sizes[1:])
        ):
            raise ValueError(
                "kernel_sizes must be strictly increasing from fine to coarse."
            )

        num_components = len(self.kernel_sizes) + 1
        for name, values in (
            ("reservoir_norm_bounds", self.reservoir_norm_bounds),
            ("input_scales", self.input_scales),
            ("connectivities", self.connectivities),
        ):
            if len(values) != num_components:
                raise ValueError(
                    f"{name} must contain {num_components} values (one per component)."
                )
        if any(not 0.0 < r < 1.0 for r in self.reservoir_norm_bounds):
            raise ValueError("reservoir_norm_bounds must lie strictly between zero and one.")
        if any(
            right < left
            for left, right in zip(
                self.reservoir_norm_bounds, self.reservoir_norm_bounds[1:]
            )
        ):
            raise ValueError(
                "reservoir_norm_bounds must be non-decreasing from fine to coarse "
                "so the effective memory-retention bound is ordered."
            )
        if self.reservoir_size <= 0:
            raise ValueError("reservoir_size must be positive.")
        if any(scale <= 0.0 for scale in self.input_scales):
            raise ValueError("input_scales must be positive.")
        if any(not 0.0 < c <= 1.0 for c in self.connectivities):
            raise ValueError("connectivities must lie in (0, 1].")
        if not 0.0 < self.alpha_min < self.alpha_max < 1.0:
            raise ValueError("Require 0 < alpha_min < alpha_max < 1.")
        if self.min_scale_gap < 0.0:
            raise ValueError("min_scale_gap must be non-negative.")
        if self.horizon_reference <= 0:
            raise ValueError("horizon_reference must be positive.")
        if self.target_dim <= 0 or not 0 <= self.target_index < self.enc_in:
            raise ValueError("target_index and target_dim must select input channels.")
        if self.target_index + self.target_dim > self.enc_in:
            raise ValueError("target_index + target_dim must not exceed enc_in.")
        if self.filter_offset_scale < 0.0:
            raise ValueError("filter_offset_scale must be non-negative.")
        if not 0.0 <= self.kernel_entropy_floor <= 1.0:
            raise ValueError("kernel_entropy_floor must be in [0, 1].")
        if self.variant == "enhanced" and not 1 <= self.top_k <= num_components:
            raise ValueError(
                f"top_k must be between 1 and {num_components} for the enhanced model."
            )
        if self.variant == "enhanced" and self.top_k == 1:
            raise ValueError(
                "top_k=1 blocks most forecast-loss gradients to a hard router; use top_k>=2."
            )
        if self.train_ratio <= 0 or self.val_ratio <= 0:
            raise ValueError("train_ratio and val_ratio must be positive.")
        if self.train_ratio + self.val_ratio >= 1.0:
            raise ValueError("train_ratio + val_ratio must be smaller than one.")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1).")
        if self.epochs <= 0 or self.batch_size <= 0:
            raise ValueError("epochs and batch_size must be positive.")
        if self.learning_rate <= 0.0 or self.weight_decay < 0.0:
            raise ValueError("learning_rate must be positive and weight_decay non-negative.")
        if self.mse_weight < 0.0 or self.mae_weight < 0.0:
            raise ValueError("Forecast-loss weights must be non-negative.")
        if self.mse_weight + self.mae_weight <= 0.0:
            raise ValueError("At least one forecast-loss weight must be positive.")
        if self.lambda_kernel < 0.0 or self.lambda_load_balance < 0.0:
            raise ValueError("Auxiliary-loss weights must be non-negative.")
        if self.grad_clip <= 0.0 or self.patience <= 0:
            raise ValueError("grad_clip and patience must be positive.")
        if self.train_stride <= 0 or self.eval_stride <= 0:
            raise ValueError("Window strides must be positive.")
        if self.num_workers < 0:
            raise ValueError("num_workers must be non-negative.")
        return self

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
