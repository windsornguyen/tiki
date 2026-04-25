# Tensor Parallelism (TP)

Tensor Parallelism shards individual weight matrices across ranks. Each rank holds 1/N of each large tensor.

## Sharding Patterns

### Column-Parallel (output dimension)

```
W: [in_features, out_features]
→ Shard along dim=1 (output)
→ Each rank: W_local: [in_features, out_features/N]
```

- Input: replicated on all ranks
- Output: partial, needs all-gather
- Used for: QKV projections, MLP up-projection

### Row-Parallel (input dimension)

```
W: [in_features, out_features]
→ Shard along dim=0 (input)
→ Each rank: W_local: [in_features/N, out_features]
```

- Input: must be sharded (scatter or from previous column-parallel)
- Output: partial, needs all-reduce to sum
- Used for: output projection, MLP down-projection

## Transformer TP Layout

```
Input (replicated)
    │
    ▼
┌─────────────────────────────────────┐
│  QKV Projection (column-parallel)   │  all-gather Q,K,V
│  [hidden, 3*hidden] → [hidden, 3*hidden/N]
└─────────────────────────────────────┘
    │
    ▼
┌─────────────────────────────────────┐
│  Attention (local per rank)         │
│  Each rank: N/TP heads              │
└─────────────────────────────────────┘
    │
    ▼
┌─────────────────────────────────────┐
│  Output Projection (row-parallel)   │  all-reduce
│  [hidden/N, hidden] → [hidden, hidden]
└─────────────────────────────────────┘
    │
    ▼
Output (replicated)
```

## PyTorch DTensor API

```python
from torch.distributed.tensor import Shard, Replicate
from torch.distributed.tensor.parallel import parallelize_module

# Column-parallel: shard output dim
col_plan = {"weight": Shard(1), "bias": Shard(0)}

# Row-parallel: shard input dim
row_plan = {"weight": Shard(0)}

# Apply to module
parallelize_module(linear, mesh["tp"], col_plan)
```

## References

- [PyTorch TP Tutorial](https://pytorch.org/tutorials/intermediate/TP_tutorial.html)
- [Megatron-LM Paper](https://arxiv.org/abs/1909.08053)
