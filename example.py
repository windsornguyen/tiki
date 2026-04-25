#!/usr/bin/env python3
# Copyright (c) 2025 Dedalus Labs, Inc.
# SPDX-License-Identifier: MIT
"""Northstar example: what elite-tier PyTorch training looks like.

Run single-GPU:
    python example.py

Run single-GPU with config:
    python example.py --config config.toml

Run distributed (8 GPUs):
    torchrun --nproc_per_node=8 example.py --config config.toml

This demonstrates:
    - Config-driven training via TOML + pydantic validation
    - Feature-based composition (no nested with blocks)
    - Proper distributed setup/teardown
    - Gradient accumulation with AMP
    - Logging and metric tracking stubs
    - Checkpoint save/load stubs
"""

from __future__ import annotations

import argparse
import logging
import os
import time
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Self

import pydantic.dataclasses
from pydantic import Field

import torch
import torch.distributed as dist
from torch import nn, optim
from torch.utils.data import DataLoader, TensorDataset

from tiki.training.accumulator import Accumulator
from tiki.training.session import maybe_autocast, training_session
from tiki.training.state import TrainFlags
from tiki.utils.device import get_device


# =============================================================================
# CONFIG (pydantic dataclasses + TOML)
# =============================================================================


@pydantic.dataclasses.dataclass
class ModelConfig:
    """Model architecture configuration."""

    d_model: int = 512
    n_layers: int = Field(default=6, ge=1)
    n_heads: int = Field(default=8, ge=1)
    vocab_size: int = Field(default=32000, ge=1)
    max_seq_len: int = Field(default=1024, ge=1)

    @classmethod
    def from_toml(cls, path: Path | str) -> Self:
        """Load from TOML file's [model] section."""
        with Path(path).open("rb") as f:
            data = tomllib.load(f)
        return cls(**data.get("model", {}))


@pydantic.dataclasses.dataclass
class RunConfig:
    """Training run configuration (non-feature settings)."""

    # Training
    batch_size: int = Field(default=32, ge=1)
    lr: float = Field(default=3e-4, gt=0)
    weight_decay: float = Field(default=0.1, ge=0)
    max_steps: int = Field(default=1000, ge=1)
    warmup_steps: int = Field(default=100, ge=0)

    # Logging & checkpointing
    log_interval: int = Field(default=10, ge=1)
    checkpoint_interval: int = Field(default=100, ge=1)
    checkpoint_dir: str = "checkpoints"

    # Distributed (auto-detected, not from TOML)
    world_size: int = 1
    rank: int = 0
    local_rank: int = 0

    @classmethod
    def from_toml(cls, path: Path | str) -> Self:
        """Load from TOML file's [run] section."""
        with Path(path).open("rb") as f:
            data = tomllib.load(f)
        return cls(**data.get("run", {}))


@dataclass
class Config:
    """Master config that composes all sub-configs."""

    model: ModelConfig
    train: TrainFlags
    run: RunConfig

    @classmethod
    def from_toml(cls, path: Path | str) -> Self:
        """Load all configs from a single TOML file."""
        return cls(model=ModelConfig.from_toml(path), train=TrainFlags.from_toml(path), run=RunConfig.from_toml(path))

    @classmethod
    def default(cls) -> Self:
        """Create config with all defaults."""
        return cls(model=ModelConfig(), train=TrainFlags(), run=RunConfig())


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="tiki training example")
    parser.add_argument("--config", type=Path, default=None, help="Path to TOML config file")
    return parser.parse_args()


# =============================================================================
# LOGGING
# =============================================================================


def setup_logging(run: RunConfig) -> logging.Logger:
    """Set up logging. Only rank 0 logs to console."""
    logger = logging.getLogger("tiki")
    logger.setLevel(logging.INFO)

    if run.rank == 0:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("\033[90m%(asctime)s\033[0m %(message)s", datefmt="%H:%M:%S"))
        logger.addHandler(handler)
    else:
        logger.addHandler(logging.NullHandler())

    return logger


# =============================================================================
# DISTRIBUTED
# =============================================================================


def setup_distributed(run: RunConfig) -> torch.device:
    """Initialize distributed training if launched via torchrun."""
    if "RANK" in os.environ:
        dist.init_process_group("nccl")
        run.world_size = dist.get_world_size()
        run.rank = dist.get_rank()
        run.local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        device = torch.device(f"cuda:{run.local_rank}")
        torch.cuda.set_device(device)
    else:
        device = get_device()

    return device


def teardown_distributed() -> None:
    """Clean up distributed training."""
    if dist.is_initialized():
        dist.destroy_process_group()


# =============================================================================
# MODEL (stub)
# =============================================================================


class ToyTransformer(nn.Module):
    """Tiny transformer for demonstration. Replace with real model."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.layers = nn.ModuleList(
            [
                nn.TransformerEncoderLayer(
                    d_model=cfg.d_model, nhead=cfg.n_heads, dim_feedforward=cfg.d_model * 4, batch_first=True
                )
                for _ in range(cfg.n_layers)
            ]
        )
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.embed(x)
        for layer in self.layers:
            x = layer(x)
        return self.head(x)


# =============================================================================
# DATA (stub)
# =============================================================================


def get_dataloader(model_cfg: ModelConfig, run: RunConfig, train: TrainFlags) -> DataLoader[tuple[torch.Tensor, ...]]:
    """Create dataloader. Stub with random data."""
    n_samples = run.batch_size * run.max_steps * train.grad_accum_steps
    x = torch.randint(0, model_cfg.vocab_size, (n_samples, model_cfg.max_seq_len))
    y = torch.randint(0, model_cfg.vocab_size, (n_samples, model_cfg.max_seq_len))
    dataset = TensorDataset(x, y)
    return DataLoader(dataset, batch_size=run.batch_size, shuffle=True, pin_memory=True, num_workers=0)


# =============================================================================
# METRICS
# =============================================================================


@dataclass
class Metrics:
    """Training metrics tracker."""

    loss_sum: float = 0.0
    tokens: int = 0
    start_time: float = field(default_factory=time.time)
    step_start: float = field(default_factory=time.time)

    def update(self, loss: float, batch_tokens: int) -> None:
        self.loss_sum += loss
        self.tokens += batch_tokens

    def reset(self) -> None:
        self.loss_sum = 0.0
        self.tokens = 0
        self.step_start = time.time()

    def compute(self, step: int) -> dict[str, Any]:
        elapsed = time.time() - self.step_start
        total_elapsed = time.time() - self.start_time
        tokens_per_sec = self.tokens / elapsed if elapsed > 0 else 0
        return {
            "step": step,
            "loss": self.loss_sum / max(1, self.tokens),
            "tokens/s": tokens_per_sec,
            "elapsed": total_elapsed,
        }


def log_metrics(logger: logging.Logger, metrics: dict[str, Any]) -> None:
    """Pretty-print metrics."""
    parts = [
        f"\033[1mstep {metrics['step']:>6}\033[0m",
        f"loss \033[93m{metrics['loss']:.4f}\033[0m",
        f"tok/s \033[92m{metrics['tokens/s']:,.0f}\033[0m",
    ]
    logger.info(" │ ".join(parts))


# =============================================================================
# CHECKPOINTING (stubs)
# =============================================================================


def save_checkpoint(
    run: RunConfig, model: nn.Module, optimizer: optim.Optimizer, step: int, logger: logging.Logger
) -> None:
    """Save checkpoint. Stub for distributed checkpointing."""
    if run.rank != 0:
        return

    ckpt_dir = Path(run.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    path = ckpt_dir / f"step_{step}.pt"
    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "step": step}, path)
    logger.info(f"Saved checkpoint: {path}")


def load_checkpoint(run: RunConfig, model: nn.Module, optimizer: optim.Optimizer, logger: logging.Logger) -> int:
    """Load latest checkpoint. Returns step number (0 if none found)."""
    ckpt_dir = Path(run.checkpoint_dir)
    if not ckpt_dir.exists():
        return 0

    checkpoints = sorted(ckpt_dir.glob("step_*.pt"))
    if not checkpoints:
        return 0

    path = checkpoints[-1]
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(ckpt["model"])
    optimizer.load_state_dict(ckpt["optimizer"])
    step = ckpt["step"]
    logger.info(f"Loaded checkpoint: {path} (step {step})")
    return step


# =============================================================================
# TRAINING LOOP
# =============================================================================


def train(config: Config, device: torch.device, logger: logging.Logger) -> None:
    """Main training loop."""
    model_cfg, flags, run = config.model, config.train, config.run

    # Model & optimizer
    model = ToyTransformer(model_cfg)
    optimizer = optim.AdamW(model.parameters(), lr=run.lr, weight_decay=run.weight_decay, fused=device.type == "cuda")
    loss_fn = nn.CrossEntropyLoss()

    # Data
    dataloader = get_dataloader(model_cfg, run, flags)
    data_iter = iter(dataloader)

    # Resume from checkpoint
    start_step = load_checkpoint(run, model, optimizer, logger)

    # ==========================================================================
    # THE PATTERN: training_session composes all features via ExitStack
    # ==========================================================================
    with training_session(flags, model, optimizer, device) as (model, state, stack):
        accum = Accumulator(flags, state, optimizer)
        model.train()

        metrics = Metrics()
        logger.info(f"Starting training from step {start_step}")
        logger.info(f"  AMP: {flags.use_amp} ({flags.amp_dtype}), compile: {flags.compile}")
        logger.info(f"  grad_accum: {flags.grad_accum_steps}, clip: {flags.clip_grad_norm}")

        while state.global_step < run.max_steps:
            # Get batch (restart iterator if exhausted)
            try:
                xb, yb = next(data_iter)
            except StopIteration:
                data_iter = iter(dataloader)
                xb, yb = next(data_iter)

            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)

            stack.before_iter()

            with maybe_autocast(state):
                logits = model(xb)
                loss = loss_fn(logits.view(-1, model_cfg.vocab_size), yb.view(-1))
                loss = loss / flags.grad_accum_steps

            accum.backward(loss)
            batch_tokens = xb.numel()
            metrics.update(loss.item() * flags.grad_accum_steps, batch_tokens)
            stepped = accum.maybe_step(model)

            stack.after_iter()

            if stepped:
                if state.global_step % run.log_interval == 0:
                    log_metrics(logger, metrics.compute(state.global_step))
                    metrics.reset()

                if state.global_step % run.checkpoint_interval == 0:
                    save_checkpoint(run, model, optimizer, state.global_step, logger)

        save_checkpoint(run, model, optimizer, state.global_step, logger)
        logger.info(f"Training complete. Final step: {state.global_step}")


# =============================================================================
# MAIN
# =============================================================================


def main() -> None:
    args = parse_args()

    # Load config from TOML or use defaults
    if args.config and args.config.exists():
        config = Config.from_toml(args.config)
    else:
        config = Config.default()

    device = setup_distributed(config.run)
    logger = setup_logging(config.run)

    try:
        train(config, device, logger)
    finally:
        teardown_distributed()


if __name__ == "__main__":
    main()
