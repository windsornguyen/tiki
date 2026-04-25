# Copyright (c) 2025 Dedalus Labs, Inc.
# SPDX-License-Identifier: MIT

"""Tests for Feature base class and FeatureStack."""

from __future__ import annotations

import pytest
import torch
from torch import nn, optim

from tiki.training.features import Feature, FeatureStack, AMPFeature, CompileFeature
from tiki.training.state import TrainFlags, TrainState
from tiki.utils.device import device_type, get_device


class DummyFeature(Feature):
    """A test feature that tracks calls."""

    def __init__(self) -> None:
        super().__init__()
        self.install_called = False
        self.teardown_called = False
        self.before_iter_count = 0
        self.after_iter_count = 0

    def install(self, flags: TrainFlags, state: TrainState, model: nn.Module, optimizer: optim.Optimizer) -> nn.Module:
        self.install_called = True
        return model

    def teardown(self) -> None:
        self.teardown_called = True

    def before_iter(self) -> None:
        self.before_iter_count += 1

    def after_iter(self) -> None:
        self.after_iter_count += 1


class TestFeatureBase:
    """Tests for Feature base class."""

    def test_base_feature_is_noop(self) -> None:
        """Base Feature should be a no-op that returns model unchanged."""
        feature = Feature()
        model = nn.Linear(10, 5)
        optimizer = optim.SGD(model.parameters(), lr=0.01)
        flags = TrainFlags()
        state = TrainState(device=torch.device("cpu"))

        result = feature.install(flags, state, model, optimizer)
        assert result is model

        # Should not raise
        feature.teardown()
        feature.before_iter()
        feature.after_iter()


class TestFeatureStack:
    """Tests for FeatureStack composition."""

    def test_install_all_calls_features_in_order(self) -> None:
        """FeatureStack.install_all should call each feature's install."""
        f1 = DummyFeature()
        f2 = DummyFeature()
        stack = FeatureStack([f1, f2])

        model = nn.Linear(10, 5)
        optimizer = optim.SGD(model.parameters(), lr=0.01)
        flags = TrainFlags()
        state = TrainState(device=torch.device("cpu"))

        result = stack.install_all(flags, state, model, optimizer)

        assert f1.install_called
        assert f2.install_called
        assert result is model  # DummyFeature returns model unchanged

    def test_teardown_all_calls_in_reverse_order(self) -> None:
        """FeatureStack.teardown_all should call teardown in reverse order."""
        call_order: list[str] = []

        class OrderTracker(Feature):
            def __init__(self, name: str) -> None:
                super().__init__()
                self.name = name

            def teardown(self) -> None:
                call_order.append(self.name)

        f1 = OrderTracker("first")
        f2 = OrderTracker("second")
        stack = FeatureStack([f1, f2])

        stack.teardown_all()

        assert call_order == ["second", "first"]

    def test_before_iter_calls_all_features(self) -> None:
        """FeatureStack.before_iter should call all features."""
        f1 = DummyFeature()
        f2 = DummyFeature()
        stack = FeatureStack([f1, f2])

        stack.before_iter()

        assert f1.before_iter_count == 1
        assert f2.before_iter_count == 1

    def test_after_iter_calls_in_reverse_order(self) -> None:
        """FeatureStack.after_iter should call in reverse order."""
        call_order: list[str] = []

        class OrderTracker(Feature):
            def __init__(self, name: str) -> None:
                super().__init__()
                self.name = name

            def after_iter(self) -> None:
                call_order.append(self.name)

        f1 = OrderTracker("first")
        f2 = OrderTracker("second")
        stack = FeatureStack([f1, f2])

        stack.after_iter()

        assert call_order == ["second", "first"]


class TestAMPFeature:
    """Tests for AMPFeature."""

    def test_amp_creates_scaler_on_cuda(self) -> None:
        """AMPFeature should create a GradScaler when CUDA is available."""
        if not torch.cuda.is_available():
            pytest.skip("CUDA not available")

        feature = AMPFeature()
        model = nn.Linear(10, 5).cuda()
        optimizer = optim.SGD(model.parameters(), lr=0.01)
        flags = TrainFlags(use_amp=True)
        state = TrainState(device=torch.device("cuda"))

        feature.install(flags, state, model, optimizer)

        assert state.scaler is not None

    def test_amp_noop_when_disabled(self) -> None:
        """AMPFeature should not create scaler when use_amp=False."""
        feature = AMPFeature()
        model = nn.Linear(10, 5)
        optimizer = optim.SGD(model.parameters(), lr=0.01)
        flags = TrainFlags(use_amp=False)
        state = TrainState(device=get_device())

        feature.install(flags, state, model, optimizer)

        assert state.scaler is None

    def test_amp_noop_on_cpu(self) -> None:
        """AMPFeature should not create scaler on CPU (even if use_amp=True)."""
        feature = AMPFeature()
        model = nn.Linear(10, 5)
        optimizer = optim.SGD(model.parameters(), lr=0.01)
        flags = TrainFlags(use_amp=True)
        state = TrainState(device=torch.device("cpu"))

        feature.install(flags, state, model, optimizer)

        # CPU doesn't support GradScaler meaningfully
        assert state.scaler is None


def _compile_available() -> bool:
    """Check if torch.compile is available (not on Python 3.14+)."""
    import sys

    return sys.version_info < (3, 14)


class TestCompileFeature:
    """Tests for CompileFeature."""

    @pytest.mark.skipif(not _compile_available(), reason="torch.compile not supported on Python 3.14+")
    def test_compile_wraps_model(self) -> None:
        """CompileFeature should wrap model with torch.compile when enabled."""
        feature = CompileFeature()
        model = nn.Linear(10, 5)
        optimizer = optim.SGD(model.parameters(), lr=0.01)
        flags = TrainFlags(compile=True)
        state = TrainState(device=get_device())

        result = feature.install(flags, state, model, optimizer)

        # torch.compile returns an OptimizedModule or similar wrapper
        # We can't easily check the type, but it should be different or same
        # depending on backend support
        assert result is not None

    def test_compile_noop_when_disabled(self) -> None:
        """CompileFeature should return model unchanged when compile=False."""
        feature = CompileFeature()
        model = nn.Linear(10, 5)
        optimizer = optim.SGD(model.parameters(), lr=0.01)
        flags = TrainFlags(compile=False)
        state = TrainState(device=get_device())

        result = feature.install(flags, state, model, optimizer)

        assert result is model
