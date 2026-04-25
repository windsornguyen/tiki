# Copyright (c) 2025 Dedalus Labs, Inc.
# SPDX-License-Identifier: MIT

"""Expert Parallelism Feature.

Expert Parallelism (EP) distributes the experts in Mixture-of-Experts (MoE)
layers across ranks. Each rank holds a subset of experts.

Workflow:
1. Router selects top-k experts per token
2. all-to-all sends tokens to their assigned expert's rank
3. Each rank processes tokens with its local experts
4. all-to-all sends results back to original ranks

Important constraint: If using EP with TP, you MUST enable SP to keep
activations consistent (Megatron-LM requirement).

Reference:
    https://github.com/NVIDIA/Megatron-LM (MoE implementation)
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from torch import nn, optim

from tiki.training.features import Feature
from tiki.training.state import TrainFlags, TrainState


if TYPE_CHECKING:
    from torch.distributed.device_mesh import DeviceMesh


class EPFeature(Feature):
    """Expert Parallelism Feature.

    Distributes MoE experts across ranks.

    Example:
        feature = EPFeature(mesh=mesh, ep_dim="ep", num_experts=8)
    """

    def __init__(
        self, mesh: DeviceMesh | None = None, ep_dim: str = "ep", num_experts: int = 8, top_k: int = 2
    ) -> None:
        """Initialize EPFeature.

        Args:
            mesh: DeviceMesh with an "ep" dimension.
            ep_dim: Name of the expert-parallel dimension.
            num_experts: Total number of experts.
            top_k: Number of experts per token.
        """
        super().__init__()
        self.mesh = mesh
        self.ep_dim = ep_dim
        self.num_experts = num_experts
        self.top_k = top_k

    def install(self, flags: TrainFlags, state: TrainState, model: nn.Module, optimizer: optim.Optimizer) -> nn.Module:
        """Enable expert parallelism.

        This is a stub. Real implementation requires:
        1. Find MoE layers in model
        2. Partition experts across EP group
        3. Replace forward with all-to-all routing

        Args:
            flags: Training flags (checks flags.ep).
            state: Training state.
            model: Model with MoE layers.
            optimizer: Optimizer.

        Returns:
            Model with EP enabled.
        """
        if not flags.ep:
            return model

        # Validate: EP + TP requires SP
        if flags.tp and not flags.sp:
            msg = "Expert Parallelism with Tensor Parallelism requires Sequence Parallelism (flags.sp=True)"
            raise ValueError(msg)

        # TODO: Implement EP
        # For each MoE layer:
        #   1. Determine which experts this rank owns
        #   2. Replace forward:
        #      - Router computes expert assignments
        #      - all_to_all to send tokens to expert ranks
        #      - Local expert computation
        #      - all_to_all to send results back

        return model

    def teardown(self) -> None:
        """No special teardown needed for EP."""
