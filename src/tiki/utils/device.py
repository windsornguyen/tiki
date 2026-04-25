# Copyright (c) 2025 Dedalus Labs, Inc.
# SPDX-License-Identifier: MIT

"""Device detection utilities. Supports CUDA, MPS (Apple Silicon), and CPU fallback."""

from __future__ import annotations

from typing import TYPE_CHECKING


if TYPE_CHECKING:
    from types import ModuleType

import torch
from torch._utils import _get_available_device_type, _get_device_module


def get_device_info() -> tuple[str, ModuleType]:
    """Auto-detect best available device and return (device_type, device_module).

    Returns:
        Tuple of (device_type_str, device_module) where:
        - device_type_str: "cuda", "mps", or "cpu"
        - device_module: torch.cuda, torch.mps, or a CPU stub

    Example:
        >>> device_type, device_module = get_device_info()
        >>> device = torch.device(f"{device_type}:0" if device_type != "cpu" else "cpu")

    """
    device_type = _get_available_device_type()
    if device_type is None:
        device_type = "cpu"
    device_module = _get_device_module(device_type)
    return device_type, device_module


# Module-level singletons for convenience
device_type, device_module = get_device_info()


def get_device(local_rank: int = 0) -> torch.device:
    """Get a torch.device for the given local rank.

    Args:
        local_rank: The local device index (default 0).

    Returns:
        A torch.device appropriate for the detected device type.

    """
    if device_type == "cpu":
        return torch.device("cpu")
    return torch.device(f"{device_type}:{local_rank}")
