# Copyright (c) 2025 Dedalus Labs, Inc.
# SPDX-License-Identifier: MIT

"""Feature middleware for composable training features.

The Feature pattern allows training features (AMP, compile, FSDP, etc.) to be:
1. Installed once at training start
2. Torn down once at training end
3. Optionally hook into before/after each iteration

Features are composed via FeatureStack, which manages ordering and cleanup.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch import nn, optim

from tiki.training.state import TrainFlags, TrainState


if TYPE_CHECKING:
    pass


class Feature:
    """Base class for training features.

    Subclass this to create new features. Override methods as needed:
    - install(): Called once to set up the feature (may wrap/transform model)
    - teardown(): Called once to clean up resources
    - before_iter(): Called at start of each training iteration
    - after_iter(): Called at end of each training iteration

    Example:
        class MyFeature(Feature):
            def install(self, flags, state, model, optimizer):
                # Do setup, possibly wrap model
                return wrapped_model
    """

    def install(
        self,
        flags: TrainFlags,
        state: TrainState,
        model: nn.Module,
        optimizer: optim.Optimizer,
    ) -> nn.Module:
        """Install the feature. May wrap/transform the model.

        Args:
            flags: Training configuration flags.
            state: Mutable training state.
            model: The model (may be modified by prior features).
            optimizer: The optimizer.

        Returns:
            The model (possibly wrapped/transformed).
        """
        return model

    def teardown(self) -> None:
        """Clean up resources when training ends."""

    def before_iter(self) -> None:
        """Called at the start of each training iteration."""

    def after_iter(self) -> None:
        """Called at the end of each training iteration."""


class FeatureStack:
    """Composes multiple features and manages their lifecycle.

    Features are installed in order and torn down in reverse order,
    following the "stack" semantics of context managers.

    Example:
        stack = FeatureStack([AMPFeature(), CompileFeature()])
        model = stack.install_all(flags, state, model, optimizer)
        try:
            for batch in dataloader:
                stack.before_iter()
                # ... training step ...
                stack.after_iter()
        finally:
            stack.teardown_all()
    """

    def __init__(self, features: list[Feature]) -> None:
        """Initialize with a list of features.

        Args:
            features: List of Feature instances in installation order.
        """
        self.features = features

    def install_all(
        self,
        flags: TrainFlags,
        state: TrainState,
        model: nn.Module,
        optimizer: optim.Optimizer,
    ) -> nn.Module:
        """Install all features in order.

        Args:
            flags: Training configuration flags.
            state: Mutable training state.
            model: The model to transform.
            optimizer: The optimizer.

        Returns:
            The model after all features have been applied.
        """
        for feature in self.features:
            model = feature.install(flags, state, model, optimizer)
        return model

    def teardown_all(self) -> None:
        """Teardown all features in reverse order."""
        for feature in reversed(self.features):
            feature.teardown()

    def before_iter(self) -> None:
        """Call before_iter on all features in order."""
        for feature in self.features:
            feature.before_iter()

    def after_iter(self) -> None:
        """Call after_iter on all features in reverse order."""
        for feature in reversed(self.features):
            feature.after_iter()


class AMPFeature(Feature):
    """Automatic Mixed Precision feature.

    Sets up GradScaler on state when AMP is enabled and CUDA is available.
    The actual autocast scope is handled separately via maybe_autocast().
    """

    def install(
        self,
        flags: TrainFlags,
        state: TrainState,
        model: nn.Module,
        optimizer: optim.Optimizer,
    ) -> nn.Module:
        """Set up GradScaler if AMP is enabled and CUDA is available."""
        if flags.use_amp and torch.cuda.is_available() and state.device.type == "cuda":
            state.scaler = torch.amp.GradScaler("cuda")
        return model

    def teardown(self) -> None:
        """No cleanup needed for AMP."""


class CompileFeature(Feature):
    """torch.compile feature.

    Wraps the model with torch.compile() when enabled.
    """

    def install(
        self,
        flags: TrainFlags,
        state: TrainState,
        model: nn.Module,
        optimizer: optim.Optimizer,
    ) -> nn.Module:
        """Compile the model if compile flag is set."""
        if flags.compile:
            return torch.compile(model)
        return model

    def teardown(self) -> None:
        """No cleanup needed for compile."""

