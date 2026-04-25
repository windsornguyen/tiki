# Copyright (c) 2025 Dedalus Labs, Inc.
# SPDX-License-Identifier: MIT

"""Tensor Parallelism Feature.

Tensor Parallelism shards individual tensors (weights, activations) across ranks
within a layer. Two main patterns:

1. Column-parallel: Shard output dim (A @ W where W is [in, out/N])
   - Each rank computes partial output
   - Requires all-gather to reassemble

2. Row-parallel: Shard input dim (A @ W where W is [in/N, out])
   - Input must be scattered
   - Requires all-reduce to sum partial results

In transformers:
- QKV projections: column-parallel
- Output projection: row-parallel
- MLP up: column-parallel
- MLP down: row-parallel

Reference:
    https://pytorch.org/tutorials/intermediate/TP_tutorial.html
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from torch import nn, optim

from tiki.training.features import Feature
from tiki.training.state import TrainFlags, TrainState


if TYPE_CHECKING:
    from torch.distributed.device_mesh import DeviceMesh


class TPFeature(Feature):
    """Tensor Parallelism Feature.

    Applies tensor-parallel sharding to specified modules using DTensor.

    Example:
        feature = TPFeature(mesh=mesh, tp_dim="tp")
        # The feature will look for modules with `tp_plan` attribute
        # and apply the specified sharding.
    """

    def __init__(self, mesh: DeviceMesh | None = None, tp_dim: str = "tp") -> None:
        """Initialize TPFeature.

        Args:
            mesh: DeviceMesh with a "tp" dimension.
            tp_dim: Name of the tensor-parallel dimension in the mesh.
        """
        super().__init__()
        self.mesh = mesh
        self.tp_dim = tp_dim

    def install(self, flags: TrainFlags, state: TrainState, model: nn.Module, optimizer: optim.Optimizer) -> nn.Module:
        """Apply tensor parallelism to the model.

        This is a stub. Real implementation requires:
        1. Model must define `tp_plan` specifying which params to shard
        2. Use DTensor's parallelize_module() or manual distribute_tensor()

        Args:
            flags: Training flags (checks flags.tp).
            state: Training state.
            model: Model to parallelize.
            optimizer: Optimizer.

        Returns:
            Model with TP applied.
        """
        if not flags.tp:
            return model

        if self.mesh is None:
            return model

        # TODO: Implement TP via DTensor
        # from torch.distributed.tensor.parallel import parallelize_module
        # from torch.distributed.tensor import Shard, Replicate
        #
        # For each module with a tp_plan attribute:
        #   plan = {
        #       "weight": Shard(dim=0),  # column-parallel
        #       # or
        #       "weight": Shard(dim=1),  # row-parallel
        #   }
        #   parallelize_module(module, self.mesh[self.tp_dim], plan)

        return model

    def teardown(self) -> None:
        """No special teardown needed for TP."""
