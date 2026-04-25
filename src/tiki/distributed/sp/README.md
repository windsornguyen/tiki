# Sequence Parallelism (SP)

Sequence Parallelism shards activations along the sequence dimension outside of TP regions. This reduces activation memory without adding communication in token-independent ops.

## Key Insight

Operations like LayerNorm and Dropout are applied independently to each token:

- `LayerNorm(x)` normalizes each token separately
- `Dropout(x)` drops each element independently

So we can shard the sequence across ranks and each rank processes its shard locally.

## SP + TP Integration

```
                    Sequence-Parallel Region
                    ┌──────────────────────┐
                    │                      │
Input ──► LayerNorm ──► all_gather ──► QKV (TP) ──► Attention ──► reduce_scatter ──► LayerNorm ──►
          (local)       (gather seq)  (col-par)    (local)       (scatter seq)      (local)
                    │                      │
                    └──────────────────────┘
                         TP Region
```

1. **Before TP**: Activations are sequence-sharded
2. **Enter TP**: all_gather to replicate full sequence
3. **In TP**: TP ops work on full sequence, shard by head/feature
4. **Exit TP**: reduce_scatter to shard sequence again

## Memory Savings

With SP, activation memory per rank is reduced by TP degree for non-TP layers:

| Layer                 | Without SP  | With SP        |
| --------------------- | ----------- | -------------- |
| LayerNorm activations | `[B, S, H]` | `[B, S/TP, H]` |
| Dropout mask          | `[B, S, H]` | `[B, S/TP, H]` |

## When Required

**EP + TP requires SP** (Megatron-LM constraint): When combining Expert Parallelism with Tensor Parallelism, SP must be enabled to maintain correct activation shapes.

## References

- [NeMo Parallelisms](https://docs.nvidia.com/nemo-framework/user-guide/24.09/nemotoolkit/features/parallelisms.html)
- [Megatron-LM Sequence Parallelism](https://arxiv.org/abs/2205.05198)
