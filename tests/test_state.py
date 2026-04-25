# Copyright (c) 2025 Dedalus Labs, Inc.
# SPDX-License-Identifier: MIT

"""Tests for TrainFlags and TrainState dataclasses."""

from __future__ import annotations

import pytest
import torch

from tiki.training.state import TrainFlags, TrainState
from tiki.utils.device import get_device


class TestTrainFlags:
    """Tests for TrainFlags configuration dataclass."""

    def test_default_values(self) -> None:
        """TrainFlags should have sensible defaults."""
        flags = TrainFlags()
        assert flags.use_amp is True
        assert flags.grad_accum_steps == 1
        assert flags.clip_grad_norm is None
        assert flags.compile is False

    def test_custom_values(self) -> None:
        """TrainFlags should accept custom values."""
        flags = TrainFlags(use_amp=False, grad_accum_steps=4, clip_grad_norm=1.0, compile=True)
        assert flags.use_amp is False
        assert flags.grad_accum_steps == 4
        assert flags.clip_grad_norm == 1.0
        assert flags.compile is True

    def test_grad_accum_steps_must_be_positive(self) -> None:
        """grad_accum_steps should be validated as >= 1."""
        import pytest
        from pydantic import ValidationError

        with pytest.raises(ValidationError, match="greater than or equal to 1"):
            TrainFlags(grad_accum_steps=0)


class TestTrainState:
    """Tests for TrainState runtime state dataclass."""

    def test_initial_state(self) -> None:
        """TrainState should initialize with zero counters."""
        device = get_device()
        state = TrainState(device=device)
        assert state.micro_step == 0
        assert state.global_step == 0
        assert state.scaler is None

    def test_device_is_required(self) -> None:
        """TrainState requires a device."""
        device = torch.device("cpu")
        state = TrainState(device=device)
        assert state.device == device

    def test_state_is_mutable(self) -> None:
        """TrainState should allow mutation of counters."""
        state = TrainState(device=torch.device("cpu"))
        state.micro_step += 1
        state.global_step += 1
        assert state.micro_step == 1
        assert state.global_step == 1

    def test_scaler_can_be_set(self) -> None:
        """TrainState.scaler can be assigned a GradScaler."""
        state = TrainState(device=torch.device("cpu"))
        # GradScaler only makes sense for CUDA, but we can still create one
        if torch.cuda.is_available():
            state.scaler = torch.amp.GradScaler("cuda")
            assert state.scaler is not None
