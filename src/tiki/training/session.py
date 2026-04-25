# Copyright (c) 2025 Dedalus Labs, Inc.
# SPDX-License-Identifier: MIT

"""Training session context manager using ExitStack.

The training_session context manager composes multiple features without
deep nesting, using Python's ExitStack pattern.
"""

from __future__ import annotations

from contextlib import ExitStack, contextmanager
from typing import TYPE_CHECKING, Iterator

import torch
from torch import nn, optim

from tiki.training.features import AMPFeature, CompileFeature, Feature, FeatureStack
from tiki.training.state import TrainFlags, TrainState


if TYPE_CHECKING:
    pass


@contextmanager
def maybe_autocast(
    state: TrainState,
    device_type: str | None = None,
) -> Iterator[None]:
    """Context manager for optional autocast during forward pass.

    Use this inside the training loop around the forward pass:
        with maybe_autocast(state):
            pred = model(x)
            loss = loss_fn(pred, y)

    Args:
        state: Training state (checks if scaler is set).
        device_type: Override device type for autocast. If None, infers from state.device.

    Yields:
        Nothing, but enables autocast context if AMP is active.
    """
    if state.scaler is not None:
        dtype = device_type or state.device.type
        with torch.autocast(dtype, dtype=torch.float16):
            yield
    else:
        yield


def _build_default_features(flags: TrainFlags) -> list[Feature]:
    """Build the default list of features based on flags.

    Args:
        flags: Training configuration flags.

    Returns:
        List of Feature instances to install.
    """
    features: list[Feature] = []

    # AMP feature (sets up scaler)
    features.append(AMPFeature())

    # Compile feature (wraps model)
    features.append(CompileFeature())

    # Future: FSDP, TP, PP, CP, EP features would go here
    # if flags.fsdp:
    #     features.append(FSDPFeature())
    # ...

    return features


@contextmanager
def training_session(
    flags: TrainFlags,
    model: nn.Module,
    optimizer: optim.Optimizer,
    device: torch.device,
    features: list[Feature] | None = None,
) -> Iterator[tuple[nn.Module, TrainState, FeatureStack]]:
    """Context manager that sets up the training stack.

    This is the main entry point for training. It:
    1. Creates TrainState
    2. Moves model to device
    3. Installs all features (AMP, compile, FSDP, etc.)
    4. Yields (model, state, stack) for training
    5. Tears down features on exit

    Example:
        flags = TrainFlags(use_amp=True, compile=True)
        with training_session(flags, model, optimizer, device) as (m, state, stack):
            accum = Accumulator(flags, state, optimizer)
            for xb, yb in dataloader:
                with maybe_autocast(state):
                    loss = loss_fn(m(xb), yb)
                accum.backward(loss)
                accum.maybe_step(m)

    Args:
        flags: Training configuration flags.
        model: The model to train.
        optimizer: The optimizer.
        device: Target device.
        features: Optional custom list of features. If None, uses defaults.

    Yields:
        Tuple of (model, state, stack) where model may be wrapped.
    """
    state = TrainState(device=device)

    # Build feature list
    if features is None:
        features = _build_default_features(flags)
    stack = FeatureStack(features)

    # Move model to device
    model = model.to(device)

    with ExitStack() as exit_stack:
        # Register teardown to happen on exit
        exit_stack.callback(stack.teardown_all)

        # Install all features
        model = stack.install_all(flags, state, model, optimizer)

        yield model, state, stack

