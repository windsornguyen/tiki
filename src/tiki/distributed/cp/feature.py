# Copyright (c) 2025 Dedalus Labs, Inc.
# SPDX-License-Identifier: MIT

"""Context Parallelism Feature.

Context Parallelism (CP) shards ALL activations along the sequence dimension,
not just outside TP regions like SP. This enables training with very long
sequences by distributing memory across ranks.

The tricky part is attention: each token needs to attend to all other tokens,
but tokens are split across ranks. Solutions:
- Ring Attention: Pass KV around in a ring
- Ulysses: All-to-all before/after attention

CP is complementary to TP:
- TP shards weights and some activations
- CP shards sequence dimension of activations
- Can be combined: TP groups within CP groups

Reference:
    https://docs.nvidia.com/megatron-core/developer-guide/latest/api-guide/context_parallel.html
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from torch import nn, optim

from tiki.training.features import Feature
from tiki.training.state import TrainFlags, TrainState


if TYPE_CHECKING:
    from torch.distributed.device_mesh import DeviceMesh


class CPFeature(Feature):
    """Context Parallelism Feature.

    Shards activations along sequence dimension for long-context training.

    Example:
        feature = CPFeature(mesh=mesh, cp_dim="cp", attention_impl="ring")
    """

    def __init__(self, mesh: DeviceMesh | None = None, cp_dim: str = "cp", attention_impl: str = "ring") -> None:
        """Initialize CPFeature.

        Args:
            mesh: DeviceMesh with a "cp" dimension.
            cp_dim: Name of the context-parallel dimension.
            attention_impl: Attention implementation ("ring", "ulysses").
        """
        super().__init__()
        self.mesh = mesh
        self.cp_dim = cp_dim
        self.attention_impl = attention_impl

    def install(self, flags: TrainFlags, state: TrainState, model: nn.Module, optimizer: optim.Optimizer) -> nn.Module:
        """Enable context parallelism.

        This is a stub. Real implementation requires:
        1. Replace attention with CP-aware version (ring or ulysses)
        2. Shard input embeddings along sequence
        3. Handle position encodings correctly

        Args:
            flags: Training flags (checks flags.cp).
            state: Training state.
            model: Model.
            optimizer: Optimizer.

        Returns:
            Model with CP enabled.
        """
        if not flags.cp:
            return model

        # TODO: Implement CP
        # Replace attention modules with:
        #   if self.attention_impl == "ring":
        #       RingAttention (pass KV in a ring)
        #   elif self.attention_impl == "ulysses":
        #       UlyssesAttention (all-to-all before/after)

        return model

    def teardown(self) -> None:
        """No special teardown needed for CP."""
