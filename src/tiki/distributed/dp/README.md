# Data Parallelism (DP) - FSDP2

FSDP2 (Fully Sharded Data Parallel) shards model parameters, gradients, and optimizer states across ranks to reduce memory footprint while maintaining data parallelism.

## How FSDP2 Works

```
┌─────────────────────────────────────────────────────────────────────────┐
│                           FSDP2 Workflow                                 │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                          │
│  Outside forward/backward:  Parameters fully SHARDED (1/N per rank)     │
│                                                                          │
│  ┌─────────────────────────────────────────────────────────────────┐    │
│  │ Forward:                                                         │    │
│  │   1. all-gather → unsharded params                               │    │
│  │   2. forward computation                                         │    │
│  │   3. (if reshard_after_forward) reduce-scatter → sharded params  │    │
│  └─────────────────────────────────────────────────────────────────┘    │
│                                                                          │
│  ┌─────────────────────────────────────────────────────────────────┐    │
│  │ Backward:                                                        │    │
│  │   1. all-gather → unsharded params (if resharded after fwd)      │    │
│  │   2. backward computation                                        │    │
│  │   3. reduce-scatter gradients → sharded gradients                │    │
│  └─────────────────────────────────────────────────────────────────┘    │
│                                                                          │
│  Optimizer step: Updates sharded params with sharded grads              │
│                                                                          │
└─────────────────────────────────────────────────────────────────────────┘
```

## FSDP2 vs DDP vs FSDP1

| Feature           | DDP                  | FSDP1                | FSDP2                           |
| ----------------- | -------------------- | -------------------- | ------------------------------- |
| Parameter storage | Full copy per rank   | Flat param per group | DTensor (per-param sharding)    |
| Gradient storage  | Full per rank        | Sharded              | Sharded (DTensor)               |
| Optimizer state   | Full per rank        | Sharded              | Sharded (DTensor)               |
| Memory per rank   | ~3x model size       | ~1x model size       | ~1x model size                  |
| State dict        | Full tensors         | Flat params          | DTensor (communication-free)    |
| Frozen params     | Works                | Extra memory         | Works (same group, no overhead) |
| Communication     | All-reduce gradients | All-gather + RS      | All-gather + RS                 |

## Basic Usage

### Simple Case (from TrainFlags)

```python
from tiki.distributed.dp import FSDPFeature

feature = FSDPFeature()
model = feature.install(flags, state, model, optimizer)

# IMPORTANT: Create optimizer AFTER install()
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
```

### With Module Sharding (Recommended)

Apply `fully_shard` to submodules first for compute/communication overlap:

```python
from tiki.distributed.dp import FSDPConfig, FSDPFeature

config = FSDPConfig(
    modules_to_shard=[TransformerBlock],  # Shard each layer separately
)
feature = FSDPFeature(config=config)
model = feature.install(flags, state, model, optimizer)
```

### With Mixed Precision

```python
from tiki.distributed.dp import FSDPConfig, FSDPFeature, FSDPMixedPrecision

config = FSDPConfig(
    modules_to_shard=[TransformerBlock],
    mixed_precision=FSDPMixedPrecision(
        param_dtype=torch.bfloat16,  # bf16 for forward/backward
        reduce_dtype=torch.float32,   # fp32 for gradient reduction (stability)
    ),
)
# Or use convenience constructor:
# mixed_precision=FSDPMixedPrecision.bf16_compute_fp32_reduce()
```

### Standalone Function

```python
from tiki.distributed.dp import apply_fsdp

model = apply_fsdp(
    model,
    modules_to_shard=[TransformerBlock],
    mp_dtype="bfloat16",
    reshard_after_forward=True,
)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
```

## Configuration Reference

### FSDPConfig

```python
@dataclass
class FSDPConfig:
    # Module types to wrap with fully_shard (bottom-up order)
    modules_to_shard: list[type[nn.Module]] = []

    # Parameter behavior after forward:
    # - True: FULL_SHARD (reshard after fwd, re-all-gather in bwd) [default for non-root]
    # - False: SHARD_GRAD_OP (keep unsharded after fwd) [default for root]
    # - int: partial reshard to given world size
    # - None: auto (recommended)
    reshard_after_forward: bool | int | None = None

    # Mixed precision config
    mixed_precision: FSDPMixedPrecision | None = None

    # CPU offload config
    offload: FSDPOffload = FSDPOffload()

    # Parameters to exclude from FSDP
    ignored_params: set[nn.Parameter] | None = None

    # Custom sharding dimension (default: dim 0)
    shard_placement_fn: Callable[[nn.Parameter], Shard | None] | None = None
```

### FSDPMixedPrecision

```python
@dataclass
class FSDPMixedPrecision:
    param_dtype: torch.dtype | None = None   # dtype for unsharded params
    reduce_dtype: torch.dtype | None = None  # dtype for gradient reduction
    output_dtype: torch.dtype | None = None  # dtype for forward outputs
    cast_forward_inputs: bool = True         # cast inputs to param_dtype
```

### FSDPOffload

```python
@dataclass
class FSDPOffload:
    enabled: bool = False      # Enable CPU offload
    pin_memory: bool = True    # Pin memory for faster H2D/D2H copies
```

## Advanced Usage

### Explicit Prefetching

For CPU-bound workloads or multi-layer prefetching:

```python
# Trigger first all-gather early (overlap with data loading)
feature.unshard()
x = next(dataloader)
loss = model(x).sum()
loss.backward()
```

### Gradient Accumulation Without Communication

```python
for micro_step, batch in enumerate(microbatches):
    is_last = (micro_step == num_microbatches - 1)

    # Disable gradient sync except on last microbatch
    feature.set_requires_gradient_sync(is_last)

    loss = model(batch).sum() / num_microbatches
    loss.backward()

    if is_last:
        optimizer.step()
        optimizer.zero_grad()
```

### 2D Mesh (HSDP - Hybrid Sharding)

```python
# 8 GPUs: shard across 4, replicate across 2
mesh = DeviceMesh("cuda", [[0,1,2,3], [4,5,6,7]], mesh_dim_names=("replicate", "shard"))
feature = FSDPFeature(mesh=mesh)
```

### State Dict (DTensor-based)

```python
# Saving (sharded state dict, no extra memory)
sharded_sd = model.state_dict()
torch.save(sharded_sd, "checkpoint.pt")

# Loading with DCP (recommended)
from torch.distributed.checkpoint.state_dict import set_model_state_dict, StateDictOptions
set_model_state_dict(
    model=model,
    model_state_dict=full_sd,
    options=StateDictOptions(full_state_dict=True, broadcast_from_rank0=True),
)
```

## Migration from FSDP1

| FSDP1                     | FSDP2                                                     |
| ------------------------- | --------------------------------------------------------- |
| `FSDP(model, policy)`     | `for m in model.modules(): fully_shard(m)`                |
| `FULL_SHARD`              | `reshard_after_forward=True`                              |
| `SHARD_GRAD_OP`           | `reshard_after_forward=False`                             |
| `HYBRID_SHARD`            | 2D mesh + `reshard_after_forward=True`                    |
| `no_sync()`               | `set_requires_gradient_sync(False)`                       |
| `param_init_fn`           | `model.to_empty(device="cuda")` then `reset_parameters()` |
| `sync_module_states=True` | `set_model_state_dict(..., broadcast_from_rank0=True)`    |

## When to Use

✅ Use FSDP2 when:

- Model doesn't fit on single GPU
- Want to scale beyond DDP's memory limits
- Need communication-free checkpointing
- Mixing frozen and trainable parameters

❌ Consider alternatives when:

- Model fits comfortably on single GPU (use DDP)
- Very small models with high batch sizes (DDP has less overhead)
- Need to run on non-CUDA devices (limited support)
