# Copyright (c) 2025 Dedalus Labs, Inc.
# SPDX-License-Identifier: MIT

"""Tests for device detection utilities."""

from __future__ import annotations

import torch

from tiki.utils.device import device_module, device_type, get_device, get_device_info


class TestDeviceDetection:
    """Tests for auto device detection."""

    def test_get_device_info_returns_tuple(self) -> None:
        """get_device_info should return (str, module) tuple."""
        dtype, dmodule = get_device_info()
        assert isinstance(dtype, str)
        assert dtype in {"cuda", "mps", "cpu"}
        # device_module should have synchronize or be cpu
        if dtype != "cpu":
            assert hasattr(dmodule, "synchronize")

    def test_module_level_singletons_match(self) -> None:
        """Module-level device_type/device_module should match get_device_info()."""
        dtype, dmodule = get_device_info()
        assert device_type == dtype
        assert device_module is dmodule

    def test_get_device_returns_torch_device(self) -> None:
        """get_device() should return a valid torch.device."""
        device = get_device()
        assert isinstance(device, torch.device)
        assert device.type == device_type

    def test_get_device_with_local_rank(self) -> None:
        """get_device() should respect local_rank for non-CPU devices."""
        device = get_device(local_rank=0)
        if device_type != "cpu":
            assert device.index == 0
        else:
            assert device.type == "cpu"


class TestDeviceUsability:
    """Tests that device can actually be used for tensor ops."""

    def test_can_create_tensor_on_device(self) -> None:
        """Should be able to create a tensor on the detected device."""
        device = get_device()
        x = torch.randn(2, 3, device=device)
        assert x.device.type == device_type

    def test_can_do_matmul_on_device(self) -> None:
        """Should be able to do basic ops on the detected device."""
        device = get_device()
        a = torch.randn(3, 4, device=device)
        b = torch.randn(4, 5, device=device)
        c = a @ b
        assert c.shape == (3, 5)
        assert c.device.type == device_type
