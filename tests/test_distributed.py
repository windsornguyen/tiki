# Copyright (c) 2025 Dedalus Labs, Inc.
# SPDX-License-Identifier: MIT

"""Tests for distributed training with gloo backend (CPU)."""

from __future__ import annotations

import os
import sys
import multiprocessing as mp
from typing import Any

import pytest
import torch
import torch.distributed as dist
from torch import nn, optim

from tiki.training.state import TrainFlags, TrainState
from tiki.training.accumulator import Accumulator
from tiki.training.session import training_session, maybe_autocast
from tiki.utils.device import device_type


def _worker_fn(rank: int, world_size: int, results: dict[str, Any]) -> None:
    """Worker function that runs in each distributed process."""
    try:
        # Initialize process group with gloo (works on CPU)
        os.environ["MASTER_ADDR"] = "127.0.0.1"
        os.environ["MASTER_PORT"] = "29500"
        os.environ["RANK"] = str(rank)
        os.environ["WORLD_SIZE"] = str(world_size)

        dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)

        # Simple model and optimizer
        model = nn.Linear(4, 2)
        optimizer = optim.SGD(model.parameters(), lr=0.01)
        flags = TrainFlags(use_amp=False, compile=False, grad_accum_steps=1)
        device = torch.device("cpu")

        # Each rank gets different data
        torch.manual_seed(rank)
        data = [(torch.randn(2, 4), torch.randn(2, 2)) for _ in range(2)]

        with training_session(flags, model, optimizer, device) as (m, state, stack):
            accum = Accumulator(flags, state, optimizer)
            m.train()

            for xb, yb in data:
                pred = m(xb)
                loss = ((pred - yb) ** 2).mean()
                accum.backward(loss)
                accum.maybe_step(m)

        # Store results for verification
        results[f"rank_{rank}_steps"] = state.global_step
        results[f"rank_{rank}_success"] = True

    except Exception as e:
        results[f"rank_{rank}_success"] = False
        results[f"rank_{rank}_error"] = str(e)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


class TestDistributedGloo:
    """Tests for distributed training using gloo backend."""

    @pytest.mark.slow
    def test_multi_process_training_gloo(self) -> None:
        """Test that training works across multiple processes with gloo."""
        world_size = 2

        # Use multiprocessing manager for shared state
        manager = mp.Manager()
        results: dict[str, Any] = manager.dict()

        # Spawn workers
        processes = []
        for rank in range(world_size):
            p = mp.Process(target=_worker_fn, args=(rank, world_size, results))
            p.start()
            processes.append(p)

        # Wait for all workers
        for p in processes:
            p.join(timeout=30)

        # Verify results
        for rank in range(world_size):
            assert results.get(f"rank_{rank}_success", False), (
                f"Rank {rank} failed: {results.get(f'rank_{rank}_error', 'unknown')}"
            )
            assert results.get(f"rank_{rank}_steps") == 2, f"Rank {rank} should have done 2 steps"


class TestSingleProcessDistributed:
    """Tests for distributed primitives in single-process mode."""

    def test_can_use_device_on_mps(self) -> None:
        """Verify MPS is detected and usable when available."""
        if device_type != "mps":
            pytest.skip("MPS not available")

        device = torch.device("mps")
        x = torch.randn(10, 10, device=device)
        y = x @ x.T
        assert y.device.type == "mps"
        assert y.shape == (10, 10)

    def test_training_loop_on_mps(self) -> None:
        """Full training loop test on MPS."""
        if device_type != "mps":
            pytest.skip("MPS not available")

        device = torch.device("mps")
        model = nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 4))
        optimizer = optim.AdamW(model.parameters(), lr=1e-3)
        flags = TrainFlags(use_amp=False, compile=False, grad_accum_steps=2)

        # Fake dataset
        data = [(torch.randn(4, 8), torch.randn(4, 4)) for _ in range(8)]

        with training_session(flags, model, optimizer, device) as (m, state, stack):
            accum = Accumulator(flags, state, optimizer)
            m.train()

            losses = []
            for xb, yb in data:
                xb, yb = xb.to(device), yb.to(device)
                pred = m(xb)
                loss = ((pred - yb) ** 2).mean() / flags.grad_accum_steps
                losses.append(loss.item())
                accum.backward(loss)
                accum.maybe_step(m)

        # 8 batches / 2 accum = 4 global steps
        assert state.global_step == 4
        # Loss should be finite
        assert all(loss < 1e6 for loss in losses)

    @pytest.mark.skipif(sys.version_info >= (3, 14), reason="torch.compile not supported on Python 3.14+")
    def test_compile_on_mps(self) -> None:
        """Test torch.compile works on MPS."""
        if device_type != "mps":
            pytest.skip("MPS not available")

        device = torch.device("mps")
        model = nn.Linear(4, 2)
        optimizer = optim.SGD(model.parameters(), lr=0.01)
        flags = TrainFlags(use_amp=False, compile=True, grad_accum_steps=1)

        data = [(torch.randn(2, 4), torch.randn(2, 2)) for _ in range(2)]

        with training_session(flags, model, optimizer, device) as (m, state, stack):
            accum = Accumulator(flags, state, optimizer)
            m.train()

            for xb, yb in data:
                xb, yb = xb.to(device), yb.to(device)
                pred = m(xb)
                loss = ((pred - yb) ** 2).mean()
                accum.backward(loss)
                accum.maybe_step(m)

        assert state.global_step == 2
