# Tiki

A pleasant toolkit for PyTorch training.

## Features

- **Feature Middleware Pattern** - Composable training features via `ExitStack` (no nested `with` blocks)
- **Auto Device Detection** - Seamless MPS (Apple Silicon), CUDA, and CPU support
- **Gradient Accumulation** - Clean `Accumulator` helper with AMP/GradScaler support
- **Mixed Precision** - AMP with proper scaler handling and `foreach=True` gradient clipping
- **torch.compile** - One-flag model compilation
- **Distributed Ready** - Gloo backend tested, FSDP2/TP/PP stubs for future expansion

## Quick Start

```python
from tiki import TrainFlags, training_session, maybe_autocast, Accumulator

flags = TrainFlags(use_amp=True, compile=True, grad_accum_steps=4)

with training_session(flags, model, optimizer, device) as (m, state, stack):
    accum = Accumulator(flags, state, optimizer)
    m.train()

    for xb, yb in dataloader:
        with maybe_autocast(state):
            loss = loss_fn(m(xb), yb) / flags.grad_accum_steps

        accum.backward(loss)
        if accum.maybe_step(m):
            print(f"Step {state.global_step}")
```

## Install

```bash
uv pip install tiki
```

## Development

```bash
git clone https://github.com/windsornguyen/tiki
cd tiki
uv sync
uv run pytest tests/ -v --no-cov
```

## License

MIT

## Citation

```bibtex
@software{nguyen2025tiki,
  author = {Nguyen, Windsor},
  title = {Tiki: A Pleasant PyTorch Toolkit},
  year = {2025},
  url = {https://github.com/windsornguyen/tiki}
}
```
