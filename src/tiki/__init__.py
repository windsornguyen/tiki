# Copyright (c) 2025 Dedalus Labs, Inc.
# SPDX-License-Identifier: MIT

"""Tiki: A pleasant toolkit for PyTorch training.

Core abstractions:
- TrainFlags: Configuration for training features
- TrainState: Mutable runtime state
- Feature/FeatureStack: Composable training feature middleware
- Accumulator: Gradient accumulation helper
- training_session: Main context manager for training setup
"""

from tiki.training import (
    Accumulator,
    Feature,
    FeatureStack,
    TrainFlags,
    TrainState,
    maybe_autocast,
    training_session,
)
from tiki.utils import device_module, device_type, get_device_info

__version__ = "0.0.1"

__all__ = [
    # Training
    "TrainFlags",
    "TrainState",
    "Feature",
    "FeatureStack",
    "Accumulator",
    "maybe_autocast",
    "training_session",
    # Utils
    "device_type",
    "device_module",
    "get_device_info",
]

