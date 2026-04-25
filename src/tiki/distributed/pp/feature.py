# Copyright (c) 2025 Dedalus Labs, Inc.
# SPDX-License-Identifier: MIT

"""Pipeline Parallelism Feature.

Pipeline Parallelism partitions model layers across ranks (stages). Each stage
processes a different micro-batch, with activations sent forward and gradients
sent backward via point-to-point communication.

Scheduling strategies:
- GPipe: All forward passes, then all backward passes. Simple but high memory.
- 1F1B: Interleave forward/backward. Lower memory.
- Interleaved 1F1B: Multiple model chunks per rank. Better utilization.
- DualPipe (DeepSeek): Bidirectional scheduling. Overlaps comm with compute.

Key concepts:
- Stage: A contiguous chunk of layers on one rank
- Micro-batch: Sub-batch for pipeline execution
- Bubble: Idle time at pipeline start/end

Reference:
    https://github.com/pytorch/torchtitan (pipeline.py)
    https://arxiv.org/abs/2401.10241 (DualPipe)
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from torch import nn, optim

from tiki.training.features import Feature
from tiki.training.state import TrainFlags, TrainState


if TYPE_CHECKING:
    from torch.distributed.device_mesh import DeviceMesh


class PPFeature(Feature):
    """Pipeline Parallelism Feature.

    Partitions model into stages and manages pipeline scheduling.

    Example:
        feature = PPFeature(mesh=mesh, num_stages=4, num_microbatches=8, schedule="1f1b")
        model = feature.install(flags, state, model, optimizer)
    """

    def __init__(
        self, mesh: DeviceMesh | None = None, num_stages: int = 1, num_microbatches: int = 1, schedule: str = "1f1b"
    ) -> None:
        """Initialize PPFeature.

        Args:
            mesh: DeviceMesh with a "pp" dimension.
            num_stages: Number of pipeline stages.
            num_microbatches: Number of micro-batches per batch.
            schedule: Scheduling strategy ("gpipe", "1f1b", "interleaved", "dualpipe").
        """
        super().__init__()
        self.mesh = mesh
        self.num_stages = num_stages
        self.num_microbatches = num_microbatches
        self.schedule = schedule
        self._stage_module: nn.Module | None = None

    def install(self, flags: TrainFlags, state: TrainState, model: nn.Module, optimizer: optim.Optimizer) -> nn.Module:
        """Partition model and set up pipeline.

        This is a stub. Real implementation requires:
        1. Split model layers into stages
        2. Each rank keeps only its stage's layers
        3. Set up pipeline schedule and communication

        Args:
            flags: Training flags (checks flags.pp).
            state: Training state.
            model: Full model to partition.
            optimizer: Optimizer.

        Returns:
            This rank's stage module.
        """
        if not flags.pp:
            return model

        if self.num_stages <= 1:
            return model

        # TODO: Implement PP
        # 1. Partition model:
        #    layers = list(model.children())
        #    stage_layers = layers[stage_start:stage_end]
        #    self._stage_module = nn.Sequential(*stage_layers)
        #
        # 2. Set up schedule:
        #    if self.schedule == "1f1b":
        #        self._scheduler = Interleaved1F1BScheduler(...)
        #    elif self.schedule == "dualpipe":
        #        self._scheduler = DualPipeScheduler(...)
        #
        # 3. Replace forward() to use scheduler

        return model

    def teardown(self) -> None:
        """Clean up pipeline state."""
        self._stage_module = None
