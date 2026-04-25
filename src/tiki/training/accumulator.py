# Copyright (c) 2025 Dedalus Labs, Inc.
# SPDX-License-Identifier: MIT

"""Gradient accumulation helper.

The Accumulator owns the backward/step semantics:
- Scales loss if AMP is on
- Unscales & clips gradients before stepping
- Steps every grad_accum_steps micro-batches

This is NOT a context manager because it needs stateful per-iteration logic
that doesn't map cleanly to enter/exit semantics.
"""

from __future__ import annotations

import torch
from torch import nn, optim

from tiki.training.state import TrainFlags, TrainState


class Accumulator:
    """Handles gradient accumulation and optimizer stepping.

    Example:
        accum = Accumulator(flags, state, optimizer)
        for xb, yb in dataloader:
            loss = model(xb).loss / flags.grad_accum_steps
            accum.backward(loss)
            if accum.maybe_step(model):
                # Optimizer stepped, can log metrics
                pass
    """

    def __init__(self, flags: TrainFlags, state: TrainState, optimizer: optim.Optimizer) -> None:
        """Initialize the accumulator.

        Args:
            flags: Training configuration flags.
            state: Mutable training state (has scaler, counters).
            optimizer: The optimizer to step.
        """
        self.flags = flags
        self.state = state
        self.optimizer = optimizer

    def backward(self, loss: torch.Tensor) -> None:
        """Perform backward pass, scaling loss if AMP is enabled.

        Args:
            loss: The loss tensor to backprop (should already be divided
                by grad_accum_steps if accumulating).
        """
        if self.state.scaler is not None:
            self.state.scaler.scale(loss).backward()
        else:
            loss.backward()

    def maybe_step(self, model: nn.Module) -> bool:
        """Maybe step the optimizer if we've accumulated enough gradients.

        Args:
            model: The model (needed for gradient clipping).

        Returns:
            True if an optimizer step was taken, False otherwise.
        """
        self.state.micro_step += 1

        if self.state.micro_step % self.flags.grad_accum_steps != 0:
            return False

        # Time to step!
        # Use foreach=True for faster vectorized clipping on CUDA (not supported on MPS)
        use_foreach = self.state.device.type == "cuda"

        if self.state.scaler is not None:
            # Unscale before clipping
            if self.flags.clip_grad_norm is not None:
                self.state.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), self.flags.clip_grad_norm, foreach=use_foreach)
            self.state.scaler.step(self.optimizer)
            self.state.scaler.update()
        else:
            if self.flags.clip_grad_norm is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), self.flags.clip_grad_norm, foreach=use_foreach)
            self.optimizer.step()

        self.optimizer.zero_grad(set_to_none=True)
        self.state.global_step += 1
        return True
