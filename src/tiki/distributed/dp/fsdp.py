# Copyright (c) 2025 Dedalus Labs, Inc.
# SPDX-License-Identifier: MIT

"""FSDP2 implementation for Data Parallelism.

FSDP2 (FullyShardedDataParallel) shards model parameters, gradients, and optimizer
states across ranks. Each rank holds 1/N of the model, gathers full params for
forward/backward, then reduce-scatters gradients.

Key differences from FSDP1:
- Per-parameter sharding (not per-module)
- DTensor-based sharded state_dict by default
- Better support for frozen params and mixed precision
- No flat_param abstraction

Reference:
    https://pytorch.org/docs/stable/fsdp.html
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

import torch
from torch import nn, optim

from tiki.training.features import Feature


if TYPE_CHECKING:
    from collections.abc import Callable

    from torch.distributed.device_mesh import DeviceMesh
    from torch.distributed.fsdp import CPUOffloadPolicy, MixedPrecisionPolicy, OffloadPolicy
    from torch.distributed.tensor import Shard

    from tiki.training.state import TrainFlags, TrainState


# -----------------------------------------------------------------------------
# Configuration dataclasses
# -----------------------------------------------------------------------------


@dataclass
class FSDPMixedPrecision:
    """Mixed precision configuration for FSDP2.

    Unlike torch.autocast (op-level), FSDP applies mixed precision at module boundaries.
    Low-precision activations are saved for backward; casts happen only at module entry/exit.

    Attributes:
        param_dtype: dtype for unsharded params in forward/backward. None = original dtype.
        reduce_dtype: dtype for gradient reduction. None = use param_dtype.
        output_dtype: dtype for forward outputs. None = no cast.
        cast_forward_inputs: whether to cast forward inputs to param_dtype.
    """

    param_dtype: torch.dtype | None = None
    reduce_dtype: torch.dtype | None = None
    output_dtype: torch.dtype | None = None
    cast_forward_inputs: bool = True

    def to_policy(self) -> MixedPrecisionPolicy:
        """Convert to torch.distributed.fsdp.MixedPrecisionPolicy."""
        from torch.distributed.fsdp import MixedPrecisionPolicy

        return MixedPrecisionPolicy(
            param_dtype=self.param_dtype,
            reduce_dtype=self.reduce_dtype,
            output_dtype=self.output_dtype,
            cast_forward_inputs=self.cast_forward_inputs,
        )

    @classmethod
    def from_dtype(cls, dtype: Literal["float16", "bfloat16"] | torch.dtype) -> FSDPMixedPrecision:
        """Create from a single dtype (common case: same dtype for param and reduce)."""
        if isinstance(dtype, str):
            dtype = torch.float16 if dtype == "float16" else torch.bfloat16
        return cls(param_dtype=dtype, reduce_dtype=dtype)

    @classmethod
    def bf16_compute_fp32_reduce(cls) -> FSDPMixedPrecision:
        """Common pattern: bf16 compute, fp32 gradient reduction for stability."""
        return cls(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)


@dataclass
class FSDPOffload:
    """CPU offload configuration for FSDP2.

    When enabled:
    - Sharded params are copied H2D before all-gather
    - Sharded grads are copied D2H after reduce-scatter
    - Optimizer step runs on CPU

    Attributes:
        enabled: whether to enable CPU offload.
        pin_memory: whether to pin sharded param/grad memory. Enables faster
                    copies and overlap with compute. Disable if CPU memory constrained.
    """

    enabled: bool = False
    pin_memory: bool = True

    def to_policy(self) -> OffloadPolicy | CPUOffloadPolicy:
        """Convert to torch.distributed.fsdp.OffloadPolicy or CPUOffloadPolicy."""
        from torch.distributed.fsdp import CPUOffloadPolicy, OffloadPolicy

        if self.enabled:
            return CPUOffloadPolicy(pin_memory=self.pin_memory)
        return OffloadPolicy()


@dataclass
class FSDPConfig:
    """Complete FSDP2 configuration.

    Attributes:
        modules_to_shard: Module types to wrap with fully_shard (bottom-up).
                          If empty, only wraps root module.
        reshard_after_forward: True = FULL_SHARD (reshard after fwd, re-all-gather in bwd)
                               False = SHARD_GRAD_OP (keep unsharded after fwd)
                               int = partial reshard to given world size
                               None = auto (True for non-root, False for root)
        mixed_precision: Mixed precision config. None = no MP.
        offload: CPU offload config.
        ignored_params: Parameters to exclude from FSDP (not sharded, not moved).
        shard_placement_fn: Custom function to shard on dim other than 0.
    """

    modules_to_shard: list[type[nn.Module]] = field(default_factory=list)
    reshard_after_forward: bool | int | None = None  # None = auto
    mixed_precision: FSDPMixedPrecision | None = None
    offload: FSDPOffload = field(default_factory=FSDPOffload)
    ignored_params: set[nn.Parameter] | None = None
    shard_placement_fn: "Callable[[nn.Parameter], Shard | None] | None" = None


# -----------------------------------------------------------------------------
# FSDPFeature
# -----------------------------------------------------------------------------


class FSDPFeature(Feature):
    """FSDP2 Feature for data-parallel training.

    Simple usage:
        feature = FSDPFeature()  # Uses TrainFlags to configure
        model = feature.install(flags, state, model, optimizer)

    Advanced usage:
        config = FSDPConfig(
            modules_to_shard=[TransformerBlock],
            mixed_precision=FSDPMixedPrecision.bf16_compute_fp32_reduce(),
            reshard_after_forward=True,
        )
        feature = FSDPFeature(config=config, mesh=mesh)
        model = feature.install(flags, state, model, optimizer)

    FSDP should be applied bottom-up: submodules first, then root. This allows
    each layer to be all-gathered independently for compute/comm overlap.
    """

    def __init__(self, config: FSDPConfig | None = None, mesh: DeviceMesh | None = None) -> None:
        """Initialize FSDPFeature.

        Args:
            config: FSDP configuration. If None, derives from TrainFlags in install().
            mesh: DeviceMesh for sharding. If None, uses default process group.
                  1D mesh = FSDP (full shard)
                  2D mesh = HSDP (shard on dim 1, replicate on dim 0)
        """
        super().__init__()
        self.config = config or FSDPConfig()
        self.mesh = mesh
        self._sharded_model: nn.Module | None = None

    def install(self, flags: TrainFlags, state: TrainState, model: nn.Module, optimizer: optim.Optimizer) -> nn.Module:
        """Apply FSDP2 sharding to the model.

        Args:
            flags: Training flags (checks flags.fsdp).
            state: Training state.
            model: Model to shard.
            optimizer: Optimizer (must be re-created AFTER this call for real training).

        Returns:
            Sharded model (FSDPModule).

        Note:
            In real usage, create optimizer AFTER calling install():
                model = fsdp_feature.install(flags, state, model, dummy_optimizer)
                optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
        """
        # optimizer is unused but required by Feature interface
        del optimizer

        if not flags.fsdp:
            return model

        if not torch.distributed.is_initialized():
            return model

        from torch.distributed.fsdp import fully_shard

        # Build mixed precision policy
        mp_policy = self._build_mp_policy(flags)
        offload_policy = self.config.offload.to_policy()

        mesh = self.mesh or state.mesh

        # Shard submodules first (bottom-up)
        for module in model.modules():
            if any(isinstance(module, cls) for cls in self.config.modules_to_shard):
                fully_shard(
                    module,
                    mesh=mesh,
                    reshard_after_forward=self.config.reshard_after_forward,
                    mp_policy=mp_policy,
                    offload_policy=offload_policy,
                    shard_placement_fn=self.config.shard_placement_fn,
                    ignored_params=self.config.ignored_params,
                )

        # Shard root module
        # Note: for root, if reshard_after_forward is None, FSDP2 auto-sets to False
        fully_shard(
            model,
            mesh=mesh,
            reshard_after_forward=self.config.reshard_after_forward,
            mp_policy=mp_policy,
            offload_policy=offload_policy,
            shard_placement_fn=self.config.shard_placement_fn,
            ignored_params=self.config.ignored_params,
        )

        self._sharded_model = model
        return model

    def _build_mp_policy(self, flags: TrainFlags) -> MixedPrecisionPolicy:
        """Build MixedPrecisionPolicy from config or flags."""
        from torch.distributed.fsdp import MixedPrecisionPolicy

        # Explicit config takes precedence
        if self.config.mixed_precision is not None:
            return self.config.mixed_precision.to_policy()

        # Fall back to TrainFlags
        if flags.use_amp:
            dtype = torch.float16 if flags.amp_dtype == "float16" else torch.bfloat16
            return MixedPrecisionPolicy(param_dtype=dtype, reduce_dtype=dtype)

        return MixedPrecisionPolicy()

    def teardown(self) -> None:
        """No special teardown needed for FSDP."""
        self._sharded_model = None

    # -------------------------------------------------------------------------
    # Runtime helpers (delegate to FSDPModule methods)
    # -------------------------------------------------------------------------

    def unshard(self, *, async_op: bool = False) -> object | None:
        """Manually trigger all-gather for explicit prefetching.

        Call before forward to overlap all-gather with data loading.

        Returns:
            UnshardHandle if async_op=True, else None.
        """
        if self._sharded_model is None:
            return None
        return self._sharded_model.unshard(async_op=async_op)  # type: ignore[attr-defined]

    def reshard(self) -> None:
        """Manually reshard parameters."""
        if self._sharded_model is not None:
            self._sharded_model.reshard()  # type: ignore[attr-defined]

    def set_requires_gradient_sync(self, requires_sync: bool, *, recurse: bool = True) -> None:  # noqa: FBT001
        """Enable/disable gradient sync. Use for gradient accumulation without communication.

        Equivalent to FSDP1's no_sync() context manager.
        """
        if self._sharded_model is not None:
            self._sharded_model.set_requires_gradient_sync(requires_sync, recurse=recurse)  # type: ignore[attr-defined]

    def set_reshard_after_forward(self, reshard: bool, *, recurse: bool = True) -> None:
        """Change reshard_after_forward at runtime.

        Useful for:
        - Setting root module to True (normally auto-False)
        - Setting to False for eval, True for training
        """
        if self._sharded_model is not None:
            self._sharded_model.set_reshard_after_forward(reshard, recurse=recurse)  # type: ignore[attr-defined]

    def set_is_last_backward(self, is_last: bool) -> None:
        """Signal last backward in microbatch sequence.

        On last backward, FSDP waits on pending gradient reduction and clears
        prefetch state. Important for microbatching / pipeline parallelism.
        """
        if self._sharded_model is not None:
            self._sharded_model.set_is_last_backward(is_last)  # type: ignore[attr-defined]


# -----------------------------------------------------------------------------
# Convenience functions
# -----------------------------------------------------------------------------


def apply_fsdp(
    model: nn.Module,
    modules_to_shard: list[type[nn.Module]] | None = None,
    mesh: DeviceMesh | None = None,
    *,
    mp_dtype: Literal["float16", "bfloat16"] | None = None,
    reshard_after_forward: bool | int | None = None,
    offload_to_cpu: bool = False,
) -> nn.Module:
    """Apply FSDP2 to a model (standalone function, no Feature integration).

    Simple wrapper for common cases. For advanced config, use FSDPFeature directly.

    Args:
        model: Model to shard.
        modules_to_shard: Module types to wrap (bottom-up). None = root only.
        mesh: DeviceMesh. None = default.
        mp_dtype: Mixed precision dtype. None = no MP.
        reshard_after_forward: See FSDPConfig. None = auto.
        offload_to_cpu: Enable CPU offload.

    Returns:
        Sharded model (FSDPModule).

    Example:
        model = apply_fsdp(model, [TransformerBlock], mp_dtype="bfloat16")
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    """
    if not torch.distributed.is_initialized():
        return model

    from torch.distributed.fsdp import CPUOffloadPolicy, MixedPrecisionPolicy, OffloadPolicy, fully_shard

    # Build policies
    mp_policy = MixedPrecisionPolicy()
    if mp_dtype is not None:
        dtype = torch.float16 if mp_dtype == "float16" else torch.bfloat16
        mp_policy = MixedPrecisionPolicy(param_dtype=dtype, reduce_dtype=dtype)

    offload_policy: OffloadPolicy | CPUOffloadPolicy = OffloadPolicy()
    if offload_to_cpu:
        offload_policy = CPUOffloadPolicy()

    # Shard submodules bottom-up
    modules_to_shard = modules_to_shard or []
    for module in model.modules():
        if any(isinstance(module, cls) for cls in modules_to_shard):
            fully_shard(
                module,
                mesh=mesh,
                reshard_after_forward=reshard_after_forward,
                mp_policy=mp_policy,
                offload_policy=offload_policy,
            )

    # Shard root
    fully_shard(
        model,
        mesh=mesh,
        reshard_after_forward=reshard_after_forward,
        mp_policy=mp_policy,
        offload_policy=offload_policy,
    )

    return model
