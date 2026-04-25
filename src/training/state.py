# Copyright (c) 2025 Dedalus Labs, Inc.
# SPDX-License-Identifier: MIT

"""Training state and configuration dataclasses."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch


if TYPE_CHECKING:
    from torch.amp import GradScaler


@dataclass
class TrainFlags:
    """Configuration flags for training features.

    These are "what to enable" settings that don't change during training.

    Attributes:
        use_amp: Enable automatic mixed precision (AMP) with GradScaler.
        grad_accum_steps: Number of micro-batches before optimizer step.
        clip_grad_norm: Max gradient norm for clipping (None = no clipping).
        compile: Enable torch.compile() on the model.
        fsdp: Enable FSDP2 (FullyShardedDataParallel).
        tp: Enable Tensor Parallelism.
        pp: Enable Pipeline Parallelism.
        cp: Enable Context Parallelism.
        ep: Enable Expert Parallelism.
    """

    use_amp: bool = True
    grad_accum_steps: int = 1
    clip_grad_norm: float | None = None
    compile: bool = False
    fsdp: bool = False
    tp: bool = False
    pp: bool = False
    cp: bool = False
    ep: bool = False


@dataclass
class TrainState:
    """Runtime state that changes during training.

    This holds mutable state like step counters, the GradScaler, etc.

    Attributes:
        device: The torch device for training.
        micro_step: Counter for micro-batches (resets conceptually per global step).
        global_step: Counter for optimizer steps taken.
        scaler: GradScaler for AMP (set by AMPFeature if enabled).
    """

    device: torch.device
    micro_step: int = 0
    global_step: int = 0
    scaler: GradScaler | None = field(default=None)
