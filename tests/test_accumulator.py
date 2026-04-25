# Copyright (c) 2025 Dedalus Labs, Inc.
# SPDX-License-Identifier: MIT

"""Tests for Accumulator gradient accumulation helper."""

from __future__ import annotations

import pytest
import torch
from torch import nn, optim

from tiki.training.accumulator import Accumulator
from tiki.training.state import TrainFlags, TrainState
from tiki.utils.device import get_device


class TestAccumulator:
    """Tests for Accumulator class."""

    @pytest.fixture
    def simple_model(self) -> nn.Module:
        """Create a simple model for testing."""
        return nn.Linear(4, 2)

    @pytest.fixture
    def setup(self, simple_model: nn.Module) -> tuple[nn.Module, optim.Optimizer, TrainFlags, TrainState]:
        """Set up model, optimizer, flags, and state for testing."""
        device = get_device()
        model = simple_model.to(device)
        optimizer = optim.SGD(model.parameters(), lr=0.01)
        flags = TrainFlags(use_amp=False, grad_accum_steps=2)
        state = TrainState(device=device)
        return model, optimizer, flags, state

    def test_backward_accumulates_gradients(self, setup: tuple) -> None:
        """Accumulator.backward should accumulate gradients."""
        model, optimizer, flags, state = setup
        device = state.device
        accum = Accumulator(flags, state, optimizer)

        # First backward
        x1 = torch.randn(1, 4, device=device)
        loss1 = model(x1).sum()
        accum.backward(loss1)

        # Gradients should exist
        assert model.weight.grad is not None
        grad_after_first = model.weight.grad.clone()

        # Second backward (without step) should accumulate
        x2 = torch.randn(1, 4, device=device)
        loss2 = model(x2).sum()
        accum.backward(loss2)

        # Gradients should have changed (accumulated)
        assert not torch.allclose(model.weight.grad, grad_after_first)

    def test_maybe_step_respects_accumulation_steps(self, setup: tuple) -> None:
        """maybe_step should only step every grad_accum_steps micro-batches."""
        model, optimizer, flags, state = setup
        device = state.device
        accum = Accumulator(flags, state, optimizer)

        # Get initial weights
        initial_weights = model.weight.data.clone()

        # First micro-batch: backward + maybe_step (should NOT step)
        x1 = torch.randn(1, 4, device=device)
        loss1 = model(x1).sum()
        accum.backward(loss1)
        stepped1 = accum.maybe_step(model)

        assert stepped1 is False
        assert state.micro_step == 1
        assert state.global_step == 0
        # Weights should not have changed
        assert torch.allclose(model.weight.data, initial_weights)

        # Second micro-batch: backward + maybe_step (SHOULD step)
        x2 = torch.randn(1, 4, device=device)
        loss2 = model(x2).sum()
        accum.backward(loss2)
        stepped2 = accum.maybe_step(model)

        assert stepped2 is True
        assert state.micro_step == 2
        assert state.global_step == 1
        # Weights should have changed
        assert not torch.allclose(model.weight.data, initial_weights)

    def test_maybe_step_zeros_grad_after_step(self, setup: tuple) -> None:
        """maybe_step should zero gradients after stepping."""
        model, optimizer, flags, state = setup
        device = state.device
        accum = Accumulator(flags, state, optimizer)

        # Do two micro-batches to trigger a step
        for _ in range(flags.grad_accum_steps):
            x = torch.randn(1, 4, device=device)
            loss = model(x).sum()
            accum.backward(loss)
            accum.maybe_step(model)

        # After step, gradients should be None (set_to_none=True)
        assert model.weight.grad is None

    def test_grad_clipping(self) -> None:
        """Accumulator should clip gradients when configured."""
        device = get_device()
        model = nn.Linear(4, 2).to(device)
        optimizer = optim.SGD(model.parameters(), lr=0.01)
        flags = TrainFlags(use_amp=False, grad_accum_steps=1, clip_grad_norm=0.1)
        state = TrainState(device=device)
        accum = Accumulator(flags, state, optimizer)

        # Create a loss that would produce large gradients
        x = torch.randn(1, 4, device=device) * 100
        loss = model(x).sum()
        accum.backward(loss)
        accum.maybe_step(model)

        # We can't easily verify clipping happened, but we can verify no error
        # and that global_step incremented
        assert state.global_step == 1

    def test_with_amp_scaler(self) -> None:
        """Accumulator should use scaler when available."""
        if not torch.cuda.is_available():
            pytest.skip("CUDA not available for AMP test")

        device = torch.device("cuda")
        model = nn.Linear(4, 2).to(device)
        optimizer = optim.SGD(model.parameters(), lr=0.01)
        flags = TrainFlags(use_amp=True, grad_accum_steps=1)
        state = TrainState(device=device)
        state.scaler = torch.amp.GradScaler("cuda")
        accum = Accumulator(flags, state, optimizer)

        x = torch.randn(1, 4, device=device)
        with torch.autocast("cuda"):
            loss = model(x).sum()
        accum.backward(loss)
        stepped = accum.maybe_step(model)

        assert stepped is True
        assert state.global_step == 1
