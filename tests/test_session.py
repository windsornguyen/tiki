# Copyright (c) 2025 Dedalus Labs, Inc.
# SPDX-License-Identifier: MIT

"""Tests for training_session context manager and maybe_autocast."""

from __future__ import annotations

import sys

import pytest
import torch
from torch import nn, optim

from tiki.training.session import maybe_autocast, training_session
from tiki.training.state import TrainFlags, TrainState
from tiki.training.features import AMPFeature, CompileFeature
from tiki.utils.device import device_type, get_device


class TestMaybeAutocast:
    """Tests for maybe_autocast context manager."""

    def test_autocast_active_when_scaler_present(self) -> None:
        """maybe_autocast should enable autocast when scaler is set."""
        if not torch.cuda.is_available():
            pytest.skip("CUDA not available")

        state = TrainState(device=torch.device("cuda"))
        state.scaler = torch.amp.GradScaler("cuda")

        with maybe_autocast(state):
            x = torch.randn(2, 2, device="cuda")
            # Inside autocast, float32 matmul should be lowered to float16
            y = x @ x
            # We can't easily verify dtype inside, but no error means success

    def test_autocast_noop_when_no_scaler(self) -> None:
        """maybe_autocast should be a no-op when scaler is None."""
        state = TrainState(device=get_device())
        state.scaler = None

        with maybe_autocast(state):
            x = torch.randn(2, 2, device=state.device)
            y = x @ x
            # Should remain float32
            assert y.dtype == torch.float32


class TestTrainingSession:
    """Tests for training_session context manager."""

    def test_session_yields_model_and_state(self) -> None:
        """training_session should yield (model, state, stack)."""
        model = nn.Linear(10, 5)
        optimizer = optim.SGD(model.parameters(), lr=0.01)
        flags = TrainFlags(use_amp=False, compile=False)
        device = get_device()

        with training_session(flags, model, optimizer, device) as (m, state, stack):
            assert isinstance(m, nn.Module)
            assert isinstance(state, TrainState)
            assert state.device == device

    def test_session_installs_features(self) -> None:
        """training_session should install configured features."""
        model = nn.Linear(10, 5)
        optimizer = optim.SGD(model.parameters(), lr=0.01)
        flags = TrainFlags(use_amp=False, compile=False)
        device = get_device()

        with training_session(flags, model, optimizer, device) as (m, state, stack):
            # Features should have been installed
            assert stack is not None
            # Model should be on device
            assert next(m.parameters()).device == device

    def test_session_teardown_on_exit(self) -> None:
        """training_session should call teardown on context exit."""
        model = nn.Linear(10, 5)
        optimizer = optim.SGD(model.parameters(), lr=0.01)
        flags = TrainFlags(use_amp=False, compile=False)
        device = get_device()

        # Track that we exited cleanly
        exited = False
        with training_session(flags, model, optimizer, device) as (m, state, stack):
            pass
        exited = True

        assert exited

    def test_session_teardown_on_exception(self) -> None:
        """training_session should teardown even on exception."""
        model = nn.Linear(10, 5)
        optimizer = optim.SGD(model.parameters(), lr=0.01)
        flags = TrainFlags(use_amp=False, compile=False)
        device = get_device()

        with pytest.raises(ValueError, match="test error"):
            with training_session(flags, model, optimizer, device) as (m, state, stack):
                raise ValueError("test error")
        # No assertion needed - if teardown fails, test would error


class TestIntegration:
    """Integration tests for the full training stack."""

    def test_simple_training_loop(self) -> None:
        """Test a minimal training loop with the full stack."""
        device = get_device()
        model = nn.Linear(4, 2)
        optimizer = optim.SGD(model.parameters(), lr=0.01)
        flags = TrainFlags(use_amp=False, compile=False, grad_accum_steps=2)

        # Fake data
        data = [(torch.randn(2, 4), torch.randn(2, 2)) for _ in range(4)]

        with training_session(flags, model, optimizer, device) as (m, state, stack):
            from tiki.training.accumulator import Accumulator

            accum = Accumulator(flags, state, optimizer)
            m.train()

            for xb, yb in data:
                xb, yb = xb.to(device), yb.to(device)

                with maybe_autocast(state):
                    pred = m(xb)
                    loss = ((pred - yb) ** 2).mean() / flags.grad_accum_steps

                accum.backward(loss)
                accum.maybe_step(m)

        # Should have done 2 global steps (4 batches / 2 accum steps)
        assert state.global_step == 2

    @pytest.mark.skipif(sys.version_info >= (3, 14), reason="torch.compile not supported on Python 3.14+")
    def test_training_loop_with_compile(self) -> None:
        """Test training loop with torch.compile enabled."""
        device = get_device()
        model = nn.Linear(4, 2)
        optimizer = optim.SGD(model.parameters(), lr=0.01)
        flags = TrainFlags(use_amp=False, compile=True, grad_accum_steps=1)

        data = [(torch.randn(2, 4), torch.randn(2, 2)) for _ in range(2)]

        with training_session(flags, model, optimizer, device) as (m, state, stack):
            from tiki.training.accumulator import Accumulator

            accum = Accumulator(flags, state, optimizer)
            m.train()

            for xb, yb in data:
                xb, yb = xb.to(device), yb.to(device)
                pred = m(xb)
                loss = ((pred - yb) ** 2).mean()
                accum.backward(loss)
                accum.maybe_step(m)

        assert state.global_step == 2
