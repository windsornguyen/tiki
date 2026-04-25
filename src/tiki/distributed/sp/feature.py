# Copyright (c) 2025 Dedalus Labs, Inc.
# SPDX-License-Identifier: MIT

"""Sequence Parallelism Feature.

Sequence Parallelism shards activations along the sequence dimension to reduce
memory. It's typically used alongside Tensor Parallelism:

- In TP regions (attention, MLP): activations are sharded by head/feature
- Outside TP regions (LayerNorm, Dropout): activations are sharded by sequence

This requires all-gather before TP regions and reduce-scatter after.

Key insight: LayerNorm and Dropout are applied independently per-token, so
sharding by sequence is valid and communication-free for those ops.

Reference:
    https://docs.nvidia.com/nemo-framework/user-guide/24.09/nemotoolkit/features/parallelisms.html
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from torch import nn, optim

from tiki.training.features import Feature
from tiki.training.state import TrainFlags, TrainState


if TYPE_CHECKING:
    from torch.distributed.device_mesh import DeviceMesh


class SPFeature(Feature):
    """Sequence Parallelism Feature.

    Enables sequence-parallel sharding of activations outside TP regions.
    Must be used with TPFeature.

    Example:
        # SP usually shares the same process group as TP
        feature = SPFeature(mesh=mesh, sp_dim="tp")
    """

    def __init__(self, mesh: DeviceMesh | None = None, sp_dim: str = "tp") -> None:
        """Initialize SPFeature.

        Args:
            mesh: DeviceMesh (SP typically uses same dim as TP).
            sp_dim: Name of the sequence-parallel dimension.
        """
        super().__init__()
        self.mesh = mesh
        self.sp_dim = sp_dim

    def install(self, flags: TrainFlags, state: TrainState, model: nn.Module, optimizer: optim.Optimizer) -> nn.Module:
        """Enable sequence parallelism.

        This is a stub. Real implementation requires:
        1. Wrap LayerNorm/Dropout with sequence-parallel versions
        2. Insert all-gather/reduce-scatter at TP region boundaries

        Args:
            flags: Training flags (checks flags.sp).
            state: Training state.
            model: Model.
            optimizer: Optimizer.

        Returns:
            Model with SP enabled.
        """
        if not flags.sp:
            return model

        # TODO: Implement SP
        # For each LayerNorm/Dropout:
        #   - Replace with SequenceParallelLayerNorm/Dropout
        #   - These operate on sharded sequence dim
        #
        # For transitions into/out of TP regions:
        #   - all_gather before TP (gather full sequence)
        #   - reduce_scatter after TP (shard sequence again)

        return model

    def teardown(self) -> None:
        """No special teardown needed for SP."""
