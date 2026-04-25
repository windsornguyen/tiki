# Copyright (c) 2025 Dedalus Labs, Inc.
# SPDX-License-Identifier: MIT

"""Vocabulary Parallelism Feature.

Vocabulary Parallelism (VP) shards the embedding and LM head layers along the
vocabulary dimension. For large vocabularies (100K+), these layers dominate
memory and compute.

Sharding strategy:
- Embedding: each rank holds vocab_size/N embeddings
  - Input: token IDs (replicated)
  - Output: embeddings (sharded, then all-gathered or kept sharded for SP)

- LM Head: each rank computes logits for vocab_size/N tokens
  - Input: hidden states (replicated or sequence-sharded)
  - Output: partial logits, need parallel cross-entropy or all-gather

Parallel Cross-Entropy:
- Each rank computes softmax with its local logits
- Requires communicating max and sum for numerical stability
- Avoids materializing full vocab logits

Reference:
    https://arxiv.org/pdf/2411.05288 (VP scheduling paper)
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from torch import nn, optim

from tiki.training.features import Feature
from tiki.training.state import TrainFlags, TrainState


if TYPE_CHECKING:
    from torch.distributed.device_mesh import DeviceMesh


class VPFeature(Feature):
    """Vocabulary Parallelism Feature.

    Shards embedding and LM head along vocabulary dimension.

    Example:
        feature = VPFeature(mesh=mesh, vp_dim="tp")  # Often shares TP group
    """

    def __init__(self, mesh: DeviceMesh | None = None, vp_dim: str = "tp", parallel_loss: bool = True) -> None:
        """Initialize VPFeature.

        Args:
            mesh: DeviceMesh.
            vp_dim: Dimension for vocab sharding (often same as TP).
            parallel_loss: Use parallel cross-entropy (avoids all-gather).
        """
        super().__init__()
        self.mesh = mesh
        self.vp_dim = vp_dim
        self.parallel_loss = parallel_loss

    def install(self, flags: TrainFlags, state: TrainState, model: nn.Module, optimizer: optim.Optimizer) -> nn.Module:
        """Enable vocabulary parallelism.

        This is a stub. Real implementation requires:
        1. Shard embedding layer along vocab dimension
        2. Shard LM head along vocab dimension
        3. Replace loss function with parallel cross-entropy

        Args:
            flags: Training flags (checks flags.vp).
            state: Training state.
            model: Model.
            optimizer: Optimizer.

        Returns:
            Model with VP enabled.
        """
        if not flags.vp:
            return model

        # TODO: Implement VP
        # 1. Shard embedding:
        #    - Split embedding weight: [vocab, dim] -> [vocab/N, dim]
        #    - Modify forward to handle token IDs for other shards
        #
        # 2. Shard LM head:
        #    - Split weight: [dim, vocab] -> [dim, vocab/N]
        #    - Output is partial logits
        #
        # 3. Parallel cross-entropy:
        #    - Compute local softmax components
        #    - all_reduce max for numerical stability
        #    - all_reduce sum(exp) for normalization
        #    - Compute local loss contribution

        return model

    def teardown(self) -> None:
        """No special teardown needed for VP."""
