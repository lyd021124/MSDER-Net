"""MSDER: reconstructive multi-scale decomposition with coupled reservoirs.

The file contains one model with two deliberately comparable variants:

* ``core`` implements the first two innovations: a reconstructive dynamic
  filter bank and a scale--memory/horizon-coupled reservoir bank.
* ``enhanced`` adds state- and horizon-conditioned Top-k scale routing.

Fixed reservoir matrices are buffers.  They are therefore saved in a
checkpoint but are not updated by the optimiser.  Gradients still propagate
through the recurrent computation to the learnable modules around them.
"""

from __future__ import annotations

import math
from dataclasses import asdict
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import torch
from torch import Tensor, nn
import torch.nn.functional as F

try:
    from .config import Config
except ImportError:  # Allows ``python model.py`` and imports from train.py.
    from config import Config


def _horizon_features(
    horizon: int,
    batch_size: int,
    device: torch.device,
    dtype: torch.dtype,
    max_horizon: int,
    reference_horizon: int,
) -> Tensor:
    """Return bounded and logarithmic encodings of the total horizon."""
    p = torch.full((batch_size, 1), float(horizon), device=device, dtype=dtype)
    relative = p / float(max(max_horizon, 1))
    logarithmic = torch.log1p(p / float(max(reference_horizon, 1)))
    return torch.cat((relative, logarithmic), dim=-1)


class ReversibleInstanceNorm(nn.Module):
    """Stateless, per-sample normalisation for forecast target channels."""

    def __init__(self, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps

    def normalize(self, x: Tensor) -> Tuple[Tensor, Tuple[Tensor, Tensor]]:
        mean = x.mean(dim=1, keepdim=True)
        std = x.var(dim=1, keepdim=True, unbiased=False).add(self.eps).sqrt()
        return (x - mean) / std, (mean, std)

    @staticmethod
    def denormalize(x: Tensor, statistics: Tuple[Tensor, Tensor]) -> Tensor:
        mean, std = statistics
        return x * std + mean


class SharedNLinear(nn.Module):
    """A shared linear baseline that supports every horizon up to ``max_len``."""

    def __init__(self, seq_len: int, max_len: int) -> None:
        super().__init__()
        self.seq_len = seq_len
        self.max_len = max_len
        self.projection = nn.Linear(seq_len, max_len)

    def forward(self, x: Tensor, horizon: int) -> Tensor:
        if x.ndim != 3 or x.size(1) != self.seq_len or x.size(-1) < 1:
            raise ValueError(
                f"SharedNLinear expects [B, {self.seq_len}, C], got {tuple(x.shape)}."
            )
        if not 1 <= horizon <= self.max_len:
            raise ValueError(f"horizon must be in [1, {self.max_len}].")
        last = x[:, -1:, :]
        centred = x - last
        forecast = self.projection(centred.transpose(1, 2)).transpose(1, 2)
        return forecast[:, :horizon, :] + last


class _SymmetricKernelStage(nn.Module):
    """Generate dynamic centred-Gaussian smoothing kernels.

    The parameterisation makes every kernel symmetric, strictly positive,
    sum-to-one and monotonically non-increasing away from its centre.  This is
    stronger than merely applying a softmax to unconstrained symmetric logits.
    """

    def __init__(
        self,
        d_model: int,
        kernel_size: int,
        hidden_dim: int,
        offset_scale: float,
    ) -> None:
        super().__init__()
        if kernel_size <= 1 or kernel_size % 2 == 0:
            raise ValueError("kernel_size must be an odd integer greater than one.")
        self.d_model = d_model
        self.kernel_size = kernel_size
        self.radius = kernel_size // 2
        self.offset_scale = offset_scale
        self.minimum_bandwidth = 0.35
        self.maximum_bandwidth = float(max(1, self.radius))
        self.raw_base_bandwidth = nn.Parameter(torch.full((d_model,), -0.4))
        self.register_buffer(
            "distances", torch.arange(-self.radius, self.radius + 1).abs().float()
        )
        self.kernel_generator = nn.Sequential(
            nn.Linear(2 * d_model, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, d_model),
        )
        # Small non-zero weights make the filter dynamic from the first update.
        nn.init.normal_(self.kernel_generator[-1].weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.kernel_generator[-1].bias)

    def _build_kernel(self, x: Tensor) -> Tensor:
        mean = x.mean(dim=1)
        std = x.var(dim=1, unbiased=False).add(1e-6).sqrt()
        summary = torch.cat((mean, std), dim=-1)
        dynamic = self.kernel_generator(summary)
        raw_bandwidth = self.raw_base_bandwidth.unsqueeze(0) + self.offset_scale * torch.tanh(
            dynamic
        )
        bandwidth = self.minimum_bandwidth + (
            self.maximum_bandwidth - self.minimum_bandwidth
        ) * torch.sigmoid(raw_bandwidth)
        distances = self.distances.to(dtype=x.dtype)[None, None, :]
        unnormalised = torch.exp(
            -0.5 * distances.square() / bandwidth.unsqueeze(-1).square().clamp_min(1e-6)
        )
        return unnormalised / unnormalised.sum(dim=-1, keepdim=True)

    def forward(self, x: Tensor) -> Tuple[Tensor, Tensor]:
        if x.ndim != 3 or x.size(-1) != self.d_model:
            raise ValueError(
                f"Filter stage expects [B, T, {self.d_model}], got {tuple(x.shape)}."
            )
        kernels = self._build_kernel(x)
        batch, length, channels = x.shape

        # Each (sample, channel) pair is an independent convolution group.
        grouped_x = x.transpose(1, 2).reshape(1, batch * channels, length)
        padding = self.kernel_size // 2
        grouped_x = F.pad(grouped_x, (padding, padding), mode="replicate")
        grouped_kernel = kernels.reshape(batch * channels, 1, self.kernel_size)
        filtered = F.conv1d(grouped_x, grouped_kernel, groups=batch * channels)
        filtered = filtered.view(batch, channels, length).transpose(1, 2)
        return filtered, kernels


class ReconstructiveDynamicFilterBank(nn.Module):
    """Telescoping filter bank with exact reconstruction by construction.

    Given ``C_0 = H``, each stage computes ``C_i = F_i(C_{i-1})`` and
    ``D_i = C_{i-1} - C_i``.  Consequently

    ``H = D_1 + ... + D_N + C_N``

    up to floating-point rounding.  Returned components are intentionally not
    normalised separately, because doing so would destroy this identity.
    """

    def __init__(
        self,
        d_model: int,
        kernel_sizes: Sequence[int],
        hidden_dim: int,
        offset_scale: float = 0.5,
        entropy_floor: float = 0.35,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.kernel_sizes = tuple(int(k) for k in kernel_sizes)
        self.entropy_floor = entropy_floor
        self.stages = nn.ModuleList(
            [
                _SymmetricKernelStage(
                    d_model=d_model,
                    kernel_size=k,
                    hidden_dim=hidden_dim,
                    offset_scale=offset_scale,
                )
                for k in self.kernel_sizes
            ]
        )

    def _kernel_regularization(self, kernels: Sequence[Tensor]) -> Tensor:
        penalties: List[Tensor] = []
        for kernel in kernels:
            entropy = -(kernel * kernel.clamp_min(1e-8).log()).sum(dim=-1)
            entropy = entropy / math.log(kernel.size(-1))
            entropy_penalty = F.relu(self.entropy_floor - entropy).square().mean()
            smoothness = (kernel[..., 1:] - kernel[..., :-1]).square().mean()
            penalties.append(entropy_penalty + 0.1 * smoothness)
        return torch.stack(penalties).mean()

    def forward(self, x: Tensor) -> Tuple[Tensor, Dict[str, Any]]:
        coarse = x
        details: List[Tensor] = []
        kernels: List[Tensor] = []
        bandwidths: List[Tensor] = []
        for stage in self.stages:
            next_coarse, kernel = stage(coarse)
            details.append(coarse - next_coarse)
            kernels.append(kernel)
            distances = stage.distances.to(dtype=kernel.dtype, device=kernel.device)
            bandwidths.append(
                (kernel * distances[None, None, :].square()).sum(dim=-1).sqrt()
            )
            coarse = next_coarse

        components = torch.stack([*details, coarse], dim=1)
        reconstruction = components.sum(dim=1)
        absolute_error = (reconstruction - x).abs()
        normalized_entropies = torch.stack(
            [
                (
                    -(kernel * kernel.clamp_min(1e-8).log()).sum(dim=-1)
                    / math.log(kernel.size(-1))
                ).mean(dim=-1)
                for kernel in kernels
            ],
            dim=1,
        )
        kernel_sum_max_error = torch.stack(
            [(kernel.sum(dim=-1) - 1.0).abs().amax() for kernel in kernels]
        ).amax()
        auxiliary: Dict[str, Any] = {
            "details": components[:, :-1],
            "coarse": components[:, -1],
            "reconstruction": reconstruction,
            "reconstruction_error": absolute_error.mean(),
            "reconstruction_max_error": absolute_error.amax(),
            "kernels": tuple(kernels),
            "kernel_bandwidths": torch.stack(bandwidths, dim=1),
            "cumulative_bandwidths": torch.stack(bandwidths, dim=1)
            .square()
            .cumsum(dim=1)
            .sqrt(),
            "kernel_normalized_entropy": normalized_entropies,
            "kernel_sum_max_error": kernel_sum_max_error,
            "kernel_regularization": self._kernel_regularization(kernels),
        }
        return components, auxiliary


class HorizonScaleLeakController(nn.Module):
    """Produce ordered leak rates with a guaranteed horizon response.

    Scales are ordered fine -> coarse.  Positive cumulative logit gaps make
    leak rates non-increasing across scales.  A strictly positive horizon
    coefficient subtracts from every scale logit, so a longer horizon always
    yields a smaller leak rate for the same encoded history (longer memory).
    """

    def __init__(
        self,
        d_model: int,
        scale_ranks: Sequence[int],
        alpha_min: float,
        alpha_max: float,
        minimum_gap: float,
        reference_horizon: int,
    ) -> None:
        super().__init__()
        num_scales = len(scale_ranks)
        if num_scales < 1:
            raise ValueError("num_scales must be positive.")
        if not 0.0 < alpha_min < alpha_max < 1.0:
            raise ValueError("Require 0 < alpha_min < alpha_max < 1.")
        if minimum_gap < 0.0:
            raise ValueError("minimum_gap must be non-negative.")
        if reference_horizon <= 0:
            raise ValueError("reference_horizon must be positive.")
        if any(right <= left for left, right in zip(scale_ranks, scale_ranks[1:])):
            raise ValueError("scale_ranks must be strictly increasing.")
        self.num_scales = num_scales
        self.alpha_min = alpha_min
        self.alpha_max = alpha_max
        self.minimum_gap = minimum_gap
        self.reference_horizon = reference_horizon
        ranks = torch.tensor(scale_ranks, dtype=torch.float32)
        if num_scales > 1:
            rank_gaps = torch.log1p(ranks[1:]) - torch.log1p(ranks[:-1])
            rank_gaps = rank_gaps / rank_gaps.mean().clamp_min(1e-8)
        else:
            rank_gaps = torch.empty(0)
        self.register_buffer("rank_gaps", rank_gaps)

        hidden = max(d_model // 2, 16)
        context_dim = d_model + num_scales
        self.base_network = nn.Sequential(
            nn.Linear(context_dim, hidden), nn.GELU(), nn.Linear(hidden, 1)
        )
        self.gap_network = (
            nn.Sequential(
                nn.Linear(context_dim, hidden),
                nn.GELU(),
                nn.Linear(hidden, num_scales - 1),
            )
            if num_scales > 1
            else None
        )
        minimum_strength = 0.01
        initial_strength = 0.10
        raw_initial = math.log(math.expm1(initial_strength - minimum_strength))
        self.minimum_horizon_strength = minimum_strength
        self.raw_horizon_strength = nn.Parameter(torch.tensor(raw_initial))

    def forward(
        self, encoded_history: Tensor, components: Tensor, horizon: int
    ) -> Tensor:
        if components.ndim != 4 or components.size(1) != self.num_scales:
            raise ValueError("components must have shape [B, S, T, D].")
        component_energy = components.square().mean(dim=-1).add(1e-8).log1p()
        component_energy = component_energy.permute(0, 2, 1)
        context = torch.cat((encoded_history, component_energy), dim=-1)
        base = self.base_network(context)
        strength = self.minimum_horizon_strength + F.softplus(
            self.raw_horizon_strength
        )
        horizon_term = math.log1p(float(horizon) / float(self.reference_horizon))
        first_logit = base - strength * horizon_term

        if self.gap_network is None:
            ordered_logits = first_logit
        else:
            gaps = self.minimum_gap + F.softplus(self.gap_network(context)) * self.rank_gaps
            ordered_logits = torch.cat(
                (first_logit, first_logit - torch.cumsum(gaps, dim=-1)), dim=-1
            )
        return self.alpha_min + (self.alpha_max - self.alpha_min) * torch.sigmoid(
            ordered_logits
        )


class FixedStableReservoir(nn.Module):
    """Echo-state recurrence with fixed, operator-norm-bounded matrices."""

    def __init__(
        self,
        input_dim: int,
        reservoir_size: int,
        operator_norm_bound: float,
        input_scale: float,
        connectivity: float,
        seed: int,
    ) -> None:
        super().__init__()
        if not 0.0 < operator_norm_bound < 1.0:
            raise ValueError("operator_norm_bound must lie in (0, 1).")
        generator = torch.Generator(device="cpu")
        generator.manual_seed(int(seed))

        w_in = (
            2.0 * torch.rand(reservoir_size, input_dim, generator=generator) - 1.0
        ) * input_scale
        w_res = 2.0 * torch.rand(
            reservoir_size, reservoir_size, generator=generator
        ) - 1.0
        mask = torch.rand(
            reservoir_size, reservoir_size, generator=generator
        ) < connectivity
        w_res = w_res * mask
        if torch.count_nonzero(w_res) == 0:
            w_res.fill_diagonal_(1.0)
        operator_norm = torch.linalg.matrix_norm(w_res, ord=2).clamp_min(1e-8)
        w_res = w_res * (operator_norm_bound / operator_norm)

        self.input_dim = input_dim
        self.reservoir_size = reservoir_size
        self.target_operator_norm = operator_norm_bound
        self.register_buffer("W_in", w_in)
        self.register_buffer("W_res", w_res)
        self.register_buffer("bias", torch.zeros(reservoir_size))

    def forward(self, x: Tensor, leak_rate: Tensor) -> Tensor:
        if x.ndim != 3 or x.size(-1) != self.input_dim:
            raise ValueError(
                f"Reservoir expects [B, T, {self.input_dim}], got {tuple(x.shape)}."
            )
        if leak_rate.shape != x.shape[:2]:
            raise ValueError(
                "leak_rate must have shape [B, T] matching the reservoir input."
            )
        batch, length, _ = x.shape
        state = x.new_zeros(batch, self.reservoir_size)
        trajectory: List[Tensor] = []
        for step in range(length):
            candidate = torch.tanh(
                F.linear(x[:, step], self.W_in)
                + F.linear(state, self.W_res, self.bias)
            )
            alpha = leak_rate[:, step].unsqueeze(-1)
            state = (1.0 - alpha) * state + alpha * candidate
            trajectory.append(state)
        return torch.stack(trajectory, dim=1)


class ScaleMemoryReservoirBank(nn.Module):
    """Pass scale-conditioned features through an ordered reservoir hierarchy."""

    def __init__(
        self,
        d_model: int,
        reservoir_size: int,
        scales: Sequence[int],
        reservoir_norm_bounds: Sequence[float],
        input_scales: Sequence[float],
        connectivities: Sequence[float],
        alpha_min: float,
        alpha_max: float,
        minimum_gap: float,
        reference_horizon: int,
        reservoir_seed: int,
    ) -> None:
        super().__init__()
        self.scales = tuple(int(s) for s in scales)
        self.num_scales = len(self.scales)
        self.leak_controller = HorizonScaleLeakController(
            d_model=d_model,
            scale_ranks=self.scales,
            alpha_min=alpha_min,
            alpha_max=alpha_max,
            minimum_gap=minimum_gap,
            reference_horizon=reference_horizon,
        )
        self.component_norms = nn.ModuleList(
            [nn.LayerNorm(d_model) for _ in range(self.num_scales)]
        )
        self.reservoirs = nn.ModuleList(
            [
                FixedStableReservoir(
                    input_dim=d_model,
                    reservoir_size=reservoir_size,
                    operator_norm_bound=reservoir_norm_bounds[index],
                    input_scale=input_scales[index],
                    connectivity=connectivities[index],
                    seed=reservoir_seed + index,
                )
                for index in range(self.num_scales)
            ]
        )
        self.output_projections = nn.ModuleList(
            [nn.Linear(reservoir_size, d_model) for _ in range(self.num_scales)]
        )
        self.output_norms = nn.ModuleList(
            [nn.LayerNorm(d_model) for _ in range(self.num_scales)]
        )
        self.register_buffer(
            "reservoir_norm_bounds",
            torch.tensor(reservoir_norm_bounds, dtype=torch.float32),
        )

    def forward(
        self,
        components: Tensor,
        encoded_history: Tensor,
        horizon: int,
        *,
        return_core_states: bool = False,
    ) -> Tuple[Tensor, Optional[Tensor], Tensor]:
        if components.ndim != 4 or components.size(1) != self.num_scales:
            raise ValueError(
                f"components must have shape [B, {self.num_scales}, T, D]."
            )
        leak_rates = self.leak_controller(encoded_history, components, horizon)
        projected_states: List[Tensor] = []
        core_states: List[Tensor] = []
        previous_layer: Optional[Tensor] = None
        for index, reservoir in enumerate(self.reservoirs):
            layer_input = components[:, index]
            if previous_layer is not None:
                layer_input = layer_input + previous_layer
            component = self.component_norms[index](layer_input)
            core = reservoir(component, leak_rates[..., index])
            projected = self.output_norms[index](self.output_projections[index](core))
            previous_layer = projected
            if return_core_states:
                core_states.append(core)
            projected_states.append(projected)
        return (
            torch.stack(projected_states, dim=1),
            torch.stack(core_states, dim=1) if return_core_states else None,
            leak_rates,
        )


class SparseScaleRouter(nn.Module):
    """Innovation 3: state- and horizon-conditioned Top-k scale fusion."""

    def __init__(
        self,
        d_model: int,
        scales: Sequence[int],
        max_horizon: int,
        reference_horizon: int,
        top_k: int,
        hidden_dim: int,
    ) -> None:
        super().__init__()
        self.num_scales = len(scales)
        if not 1 <= top_k <= self.num_scales:
            raise ValueError(f"top_k must be in [1, {self.num_scales}].")
        self.top_k = top_k
        self.max_horizon = max_horizon
        self.reference_horizon = reference_horizon
        scale_tensor = torch.tensor(scales, dtype=torch.float32)
        scale_feature = torch.log1p(scale_tensor)
        scale_feature = scale_feature.sub(scale_feature.mean())
        self.register_buffer("scale_rank_feature", scale_feature)
        self.scorer = nn.Sequential(
            nn.Linear(2 * d_model + 3, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )
        self.experts = nn.ModuleList(
            [nn.Sequential(nn.Linear(d_model, hidden_dim), nn.GELU(),
                           nn.Linear(hidden_dim, d_model))
             for _ in range(self.num_scales)]
        )

    @staticmethod
    def load_balance_loss(dense_probabilities: Tensor, mask: Tensor) -> Tensor:
        """Switch-style loss; hard load is detached, importance is differentiable."""
        num_scales = dense_probabilities.size(-1)
        importance = dense_probabilities.mean(dim=(0, 1))
        load = mask.to(dense_probabilities.dtype).mean(dim=(0, 1))
        load = load / load.sum().clamp_min(1e-8)
        return num_scales * (importance * load.detach()).sum()

    def forward(self, states: Tensor, horizon: int) -> Tuple[Tensor, Dict[str, Tensor]]:
        # states: [B, S, T, D]
        if states.ndim != 4 or states.size(1) != self.num_scales:
            raise ValueError(
                f"states must have shape [B, {self.num_scales}, T, D]."
            )
        batch, scales, length, _ = states.shape
        delta = torch.zeros_like(states)
        delta[:, :, 1:] = states[:, :, 1:] - states[:, :, :-1]
        horizon_features = _horizon_features(
            horizon,
            batch,
            states.device,
            states.dtype,
            self.max_horizon,
            self.reference_horizon,
        )
        horizon_features = horizon_features[:, None, None, :].expand(
            batch, scales, length, -1
        )
        scale_features = self.scale_rank_feature.to(states.dtype)[
            None, :, None, None
        ].expand(batch, scales, length, 1)
        features = torch.cat((states, delta, horizon_features, scale_features), dim=-1)
        logits = self.scorer(features).squeeze(-1).permute(0, 2, 1)
        dense_probabilities = torch.softmax(logits, dim=-1)

        top_values, top_indices = torch.topk(logits, self.top_k, dim=-1)
        del top_values
        mask = torch.zeros_like(logits, dtype=torch.bool).scatter_(
            -1, top_indices, True
        )
        sparse_weights = dense_probabilities * mask.to(dense_probabilities.dtype)
        sparse_weights = sparse_weights / sparse_weights.sum(dim=-1, keepdim=True).clamp_min(
            1e-8
        )
        # Route only selected positions through each learned expert. Reservoir
        # states form the shared dynamic basis; the expert MLPs are conditional.
        flat_fused = states.new_zeros(batch * length, states.size(-1))
        for expert_id, expert in enumerate(self.experts):
            selected = mask[..., expert_id].reshape(-1).nonzero().flatten()
            if selected.numel() == 0:
                continue
            state = states[:, expert_id].reshape(batch * length, -1).index_select(
                0, selected
            )
            transformed = state + expert(state)
            weight = sparse_weights[..., expert_id].reshape(-1).index_select(
                0, selected
            )
            flat_fused.index_add_(0, selected, transformed * weight.unsqueeze(-1))
        fused = flat_fused.reshape(batch, length, -1)
        router_load = mask.to(dense_probabilities.dtype).mean(dim=(0, 1))
        router_load = router_load / router_load.sum().clamp_min(1e-8)
        router_entropy = -(
            dense_probabilities * dense_probabilities.clamp_min(1e-8).log()
        ).sum(dim=-1).mean() / math.log(self.num_scales)
        auxiliary = {
            "router_logits": logits,
            "router_probabilities": dense_probabilities,
            "router_mask": mask,
            "router_weights": sparse_weights,
            "router_indices": top_indices,
            "router_load": router_load,
            "router_entropy": router_entropy,
            "load_balance": self.load_balance_loss(dense_probabilities, mask),
        }
        return fused, auxiliary


class MSDERNet(nn.Module):
    """Multi-scale Dynamic-filter Echo-state Reservoir forecasting network."""

    def __init__(self, config: Union[Config, Dict[str, Any]]) -> None:
        super().__init__()
        if isinstance(config, dict):
            config = Config(**config)
        self.config = config.validate()
        self.variant = config.variant
        self.num_scales = len(config.kernel_sizes) + 1
        # Ordinal branch ranks avoid pretending that kernel width equals the
        # effective scale of a cascade.  Actual bandwidths are diagnosed from
        # the learned kernels in ReconstructiveDynamicFilterBank.
        self.scales = tuple(range(1, self.num_scales + 1))

        self.target_norm = ReversibleInstanceNorm()
        self.input_projection = nn.Linear(config.enc_in, config.d_model)
        self.history_position = nn.Parameter(
            torch.zeros(1, config.seq_len, config.d_model)
        )
        nn.init.normal_(self.history_position, mean=0.0, std=0.02)

        self.filter_bank = ReconstructiveDynamicFilterBank(
            d_model=config.d_model,
            kernel_sizes=config.kernel_sizes,
            hidden_dim=config.filter_hidden,
            offset_scale=config.filter_offset_scale,
            entropy_floor=config.kernel_entropy_floor,
        )
        self.reservoir_bank = ScaleMemoryReservoirBank(
            d_model=config.d_model,
            reservoir_size=config.reservoir_size,
            scales=self.scales,
            reservoir_norm_bounds=config.reservoir_norm_bounds,
            input_scales=config.input_scales,
            connectivities=config.connectivities,
            alpha_min=config.alpha_min,
            alpha_max=config.alpha_max,
            minimum_gap=config.min_scale_gap,
            reference_horizon=config.horizon_reference,
            reservoir_seed=config.reservoir_seed,
        )
        self.hierarchy_logits = nn.Parameter(torch.zeros(self.num_scales))

        if self.variant == "enhanced":
            self.router: Optional[SparseScaleRouter] = SparseScaleRouter(
                d_model=config.d_model,
                scales=self.scales,
                max_horizon=config.max_pred_len,
                reference_horizon=config.horizon_reference,
                top_k=config.top_k,
                hidden_dim=config.router_hidden,
            )
            self.scale_logits = None
        else:
            self.router = None
            self.scale_logits = nn.Parameter(torch.zeros(self.num_scales))

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=config.d_model,
            nhead=config.n_heads,
            dim_feedforward=config.ffn_dim,
            dropout=config.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.temporal_encoder = nn.TransformerEncoder(
            encoder_layer, num_layers=config.transformer_layers
        )
        self.temporal_norm = nn.LayerNorm(config.d_model)
        # Keep global and reservoir pathways separate until an input-dependent
        # gate combines them. The previous encoder mixed both before fusion.
        self.dynamic_norm = nn.LayerNorm(config.d_model)
        self.branch_gate = nn.Linear(2 * config.d_model, config.d_model)

        query_input_dim = config.future_time_dim + config.external_dim
        self.future_projection = nn.Linear(query_input_dim, config.d_model)
        self.forecast_position = nn.Embedding(config.max_pred_len, config.d_model)
        self.horizon_projection = nn.Sequential(
            nn.Linear(2, config.d_model), nn.GELU(), nn.Linear(config.d_model, config.d_model)
        )
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=config.d_model,
            nhead=config.n_heads,
            dim_feedforward=config.ffn_dim,
            dropout=config.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.forecast_decoder = nn.TransformerDecoder(decoder_layer, num_layers=1)
        self.forecast_head = nn.Sequential(
            nn.LayerNorm(config.d_model), nn.Linear(config.d_model, config.target_dim)
        )
        self.linear_baseline = SharedNLinear(config.seq_len, config.max_pred_len)

    def _validate_inputs(
        self,
        x: Tensor,
        future_time: Optional[Tensor],
        external: Optional[Tensor],
        forecast_horizon: Optional[int],
    ) -> Tuple[Tensor, Optional[Tensor], int]:
        cfg = self.config
        if x.ndim != 3 or x.shape[1:] != (cfg.seq_len, cfg.enc_in):
            raise ValueError(
                f"x must have shape [B, {cfg.seq_len}, {cfg.enc_in}], got {tuple(x.shape)}."
            )
        if future_time is None:
            if forecast_horizon is None:
                raise ValueError("Provide future_time or forecast_horizon.")
            horizon = int(forecast_horizon)
            future_time = x.new_zeros(x.size(0), horizon, cfg.future_time_dim)
        else:
            if future_time.ndim != 3 or future_time.size(0) != x.size(0):
                raise ValueError("future_time must have shape [B, P, future_time_dim].")
            if future_time.size(-1) != cfg.future_time_dim:
                raise ValueError(
                    f"future_time last dimension must be {cfg.future_time_dim}."
                )
            horizon = int(future_time.size(1))
            if forecast_horizon is not None and int(forecast_horizon) != horizon:
                raise ValueError("forecast_horizon must match future_time.size(1).")
        if not 1 <= horizon <= cfg.max_pred_len:
            raise ValueError(f"horizon must be in [1, {cfg.max_pred_len}].")

        if cfg.external_dim == 0:
            if external is not None and external.numel() != 0:
                raise ValueError("external was supplied but config.external_dim is zero.")
            external = None
        else:
            if external is None:
                external = x.new_zeros(x.size(0), cfg.external_dim)
            if external.ndim != 2 or external.shape != (x.size(0), cfg.external_dim):
                raise ValueError(
                    f"external must have shape [B, {cfg.external_dim}]."
                )
        return future_time, external, horizon

    def _future_queries(
        self, future_time: Tensor, external: Optional[Tensor], horizon: int
    ) -> Tensor:
        if external is not None:
            repeated_external = external.unsqueeze(1).expand(-1, horizon, -1)
            query_features = torch.cat((future_time, repeated_external), dim=-1)
        else:
            query_features = future_time
        query = self.future_projection(query_features)
        positions = torch.arange(horizon, device=query.device)
        query = query + self.forecast_position(positions).unsqueeze(0)
        h_features = _horizon_features(
            horizon,
            query.size(0),
            query.device,
            query.dtype,
            self.config.max_pred_len,
            self.config.horizon_reference,
        )
        return query + self.horizon_projection(h_features).unsqueeze(1)

    def forward(
        self,
        x: Tensor,
        future_time: Optional[Tensor] = None,
        external: Optional[Tensor] = None,
        *,
        forecast_horizon: Optional[int] = None,
        return_aux: bool = False,
        return_diagnostics: bool = False,
    ) -> Union[Tensor, Tuple[Tensor, Dict[str, Any]]]:
        future_time, external, horizon = self._validate_inputs(
            x, future_time, external, forecast_horizon
        )
        cfg = self.config

        target_end = cfg.target_index + cfg.target_dim
        target = x[..., cfg.target_index : target_end]
        target_normalized, target_statistics = self.target_norm.normalize(target)
        model_input = torch.cat(
            (
                x[..., : cfg.target_index],
                target_normalized,
                x[..., target_end:],
            ),
            dim=-1,
        )
        # Decompose value embeddings only.  Positional encoding is added after
        # scale processing so it cannot contaminate the learned frequency bands.
        encoded = self.input_projection(model_input)

        components, filter_aux = self.filter_bank(encoded)
        states, core_states, leak_rates = self.reservoir_bank(
            components,
            encoded,
            horizon,
            return_core_states=return_diagnostics,
        )

        router_aux: Dict[str, Optional[Tensor]]
        if self.router is not None:
            fused, sparse_aux = self.router(states, horizon)
            router_aux = dict(sparse_aux)
            fusion_weights = sparse_aux["router_weights"]
        else:
            assert self.scale_logits is not None
            static_weights = torch.softmax(self.scale_logits, dim=0)
            fused = (states * static_weights[None, :, None, None]).sum(dim=1)
            fusion_weights = static_weights[None, None, :].expand(
                states.size(0), states.size(2), -1
            )
            router_aux = {
                "router_logits": None,
                "router_probabilities": None,
                "router_mask": None,
                "router_weights": None,
                "router_indices": None,
                "router_load": None,
                "router_entropy": None,
                "load_balance": encoded.new_zeros(()),
            }

        global_memory = self.temporal_norm(
            self.temporal_encoder(encoded + self.history_position)
        )
        hierarchy_weights = torch.softmax(self.hierarchy_logits, dim=0)
        hierarchy_state = (
            states * hierarchy_weights[None, :, None, None]
        ).sum(dim=1)
        dynamic_memory = self.dynamic_norm(encoded + hierarchy_state + fused)
        branch_weight = torch.sigmoid(
            self.branch_gate(torch.cat((global_memory, dynamic_memory), dim=-1))
        )
        memory = branch_weight * global_memory + (1.0 - branch_weight) * dynamic_memory
        query = self._future_queries(future_time, external, horizon)
        decoded = self.forecast_decoder(tgt=query, memory=memory)
        residual_forecast = self.forecast_head(decoded)
        baseline = self.linear_baseline(target_normalized, horizon)
        normalized_forecast = baseline + residual_forecast
        prediction = self.target_norm.denormalize(normalized_forecast, target_statistics)

        if not return_aux:
            return prediction

        leak_order_violation = (
            leak_rates[..., 1:] > leak_rates[..., :-1] + 1e-7
        ).to(leak_rates.dtype).mean()
        norm_bounds = self.reservoir_bank.reservoir_norm_bounds.to(leak_rates.dtype)
        retention_bounds = 1.0 - leak_rates * (1.0 - norm_bounds)
        memory_order_violation = (
            retention_bounds[..., 1:] < retention_bounds[..., :-1] - 1e-7
        ).to(leak_rates.dtype).mean()
        auxiliary: Dict[str, Any] = {
            "kernel_regularization": filter_aux["kernel_regularization"],
            "load_balance": router_aux["load_balance"],
            "reconstruction_error": filter_aux["reconstruction_error"].detach(),
            "reconstruction_max_error": filter_aux[
                "reconstruction_max_error"
            ].detach(),
            "kernel_bandwidths": filter_aux["kernel_bandwidths"].detach(),
            "cumulative_bandwidths": filter_aux[
                "cumulative_bandwidths"
            ].detach(),
            "kernel_normalized_entropy": filter_aux[
                "kernel_normalized_entropy"
            ].detach(),
            "kernel_sum_max_error": filter_aux["kernel_sum_max_error"].detach(),
            "leak_rates": leak_rates.detach(),
            "leak_order_violation": leak_order_violation.detach(),
            "memory_retention_bounds": retention_bounds.detach(),
            "memory_order_violation": memory_order_violation.detach(),
            "fusion_weights": fusion_weights.detach(),
            "hierarchy_weights": hierarchy_weights.detach(),
            "global_branch_weight": branch_weight.mean().detach(),
            "router_load": (
                router_aux["router_load"].detach()
                if router_aux["router_load"] is not None
                else None
            ),
            "router_entropy": (
                router_aux["router_entropy"].detach()
                if router_aux["router_entropy"] is not None
                else None
            ),
        }
        if return_diagnostics:
            diagnostic_values: Dict[str, Any] = {
                "encoded_history": encoded.detach(),
                "components": components.detach(),
                "details": filter_aux["details"].detach(),
                "coarse": filter_aux["coarse"].detach(),
                "reconstruction": filter_aux["reconstruction"].detach(),
                "kernels": tuple(kernel.detach() for kernel in filter_aux["kernels"]),
                "reservoir_states": states.detach(),
                "reservoir_core_states": (
                    core_states.detach() if core_states is not None else None
                ),
                "router_logits": (
                    router_aux["router_logits"].detach()
                    if router_aux["router_logits"] is not None
                    else None
                ),
                "router_probabilities": (
                    router_aux["router_probabilities"].detach()
                    if router_aux["router_probabilities"] is not None
                    else None
                ),
                "router_mask": router_aux["router_mask"],
                "router_weights": (
                    router_aux["router_weights"].detach()
                    if router_aux["router_weights"] is not None
                    else None
                ),
                "router_indices": router_aux["router_indices"],
            }
            auxiliary.update(diagnostic_values)
        return prediction, auxiliary

    def export_config(self) -> Dict[str, Any]:
        return asdict(self.config)


# Backwards-friendly name for code that previously imported this class.
WeatherReservoirTransformer = MSDERNet


if __name__ == "__main__":
    cfg = Config(
        seq_len=17,
        max_pred_len=5,
        train_horizons=(3, 5),
        enc_in=4,
        future_time_dim=2,
        d_model=12,
        n_heads=3,
        ffn_dim=24,
        kernel_sizes=(3, 5),
        reservoir_norm_bounds=(0.75, 0.82, 0.88),
        input_scales=(0.08, 0.08, 0.08),
        connectivities=(0.4, 0.4, 0.4),
        reservoir_size=8,
        variant="enhanced",
        top_k=2,
        dropout=0.0,
    ).validate()
    model = MSDERNet(cfg)
    history = torch.randn(2, cfg.seq_len, cfg.enc_in)
    future = torch.randn(2, cfg.max_pred_len, cfg.future_time_dim)
    forecast, diagnostics = model(
        history, future, return_aux=True, return_diagnostics=True
    )
    print("forecast:", tuple(forecast.shape))
    print("reconstruction max error:", diagnostics["reconstruction_max_error"].item())
    print("leak rates:", tuple(diagnostics["leak_rates"].shape))
    print("router weights:", tuple(diagnostics["router_weights"].shape))
