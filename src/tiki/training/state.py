# Copyright (c) 2025 Dedalus Labs, Inc.
# SPDX-License-Identifier: MIT

"""Training state and configuration dataclasses.

TrainFlags uses pydantic.dataclasses for validation.
TrainState uses stdlib dataclass (mutable runtime state with torch types).
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Self

import pydantic.dataclasses
from pydantic import Field

import torch


if TYPE_CHECKING:
    from torch.amp import GradScaler


@pydantic.dataclasses.dataclass
class TrainFlags:
    """Configuration flags for training features.

    These are "what to enable" settings that don't change during training.
    Validated on construction via pydantic.

    Attributes:
        use_amp: Enable automatic mixed precision (AMP) with GradScaler.
        amp_dtype: Dtype for autocast ("float16" or "bfloat16").
        grad_accum_steps: Number of micro-batches before optimizer step (>= 1).
        clip_grad_norm: Max gradient norm for clipping (None = no clipping, must be > 0).
        compile: Enable torch.compile() on the model.
        compile_mode: torch.compile mode ("default", "reduce-overhead", "max-autotune").
        fsdp: Enable FSDP2 (FullyShardedDataParallel).
        tp: Enable Tensor Parallelism.
        sp: Enable Sequence Parallelism.
        pp: Enable Pipeline Parallelism.
        cp: Enable Context Parallelism.
        ep: Enable Expert Parallelism.
        vp: Enable Vocabulary Parallelism.
        activation_checkpointing: Enable activation checkpointing.
        float8: Enable FP8 training.
    """

    # Precision
    use_amp: bool = True
    amp_dtype: Literal["float16", "bfloat16"] = "float16"
    float8: bool = False

    # Gradients
    grad_accum_steps: int = Field(default=1, ge=1)
    clip_grad_norm: float | None = Field(default=None, gt=0)

    # Compilation
    compile: bool = False
    compile_mode: Literal["default", "reduce-overhead", "max-autotune"] = "default"

    # Parallelism
    fsdp: bool = False
    tp: bool = False
    sp: bool = False
    pp: bool = False
    cp: bool = False
    ep: bool = False
    vp: bool = False

    # Memory
    activation_checkpointing: bool = False

    @classmethod
    def from_toml(cls, path: Path | str, section: str = "train") -> Self:
        """Load TrainFlags from a TOML file.

        Args:
            path: Path to the TOML file.
            section: Section name in the TOML file (default: "train").

        Returns:
            TrainFlags instance with values from the TOML file.

        Example:
            flags = TrainFlags.from_toml("config.toml")
        """
        with Path(path).open("rb") as f:
            data = tomllib.load(f)
        return cls(**data.get(section, {}))


@dataclass
class TrainState:
    """Runtime state that changes during training.

    This holds mutable state like step counters, the GradScaler, etc.
    Uses stdlib dataclass (not pydantic) because it contains torch types
    and is mutated during training.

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
