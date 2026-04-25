# Context Parallelism (CP)

Context Parallelism shards ALL activations along the sequence dimension for long-context training. Unlike SP (which only shards outside TP regions), CP shards everything including inside attention.

## The Attention Problem

Self-attention requires each token to attend to all other tokens:

```
Attention(Q, K, V) = softmax(Q @ K^T / sqrt(d)) @ V
```

If Q, K, V are sharded along sequence, each rank has incomplete data for the full attention computation.

## Solutions

### Ring Attention

Pass K, V tensors around in a ring:

```
Rank 0: Q0, K0, V0  ──► compute attn(Q0, K0) ──► receive K1,V1 ──► compute attn(Q0, K1) ──► ...
Rank 1: Q1, K1, V1  ──► compute attn(Q1, K1) ──► receive K2,V2 ──► compute attn(Q1, K2) ──► ...
```

- Overlaps communication with computation
- Memory efficient: only 2 KV buffers at a time
- P2P communication (send/recv)

### Ulysses (All-to-All)

Reshape and redistribute before/after attention:

```
Before attention:
  all_to_all: [B, S/CP, H, D] → [B, S, H/CP, D]  (gather sequence, shard heads)

Compute attention locally (each rank has all sequence but subset of heads)

After attention:
  all_to_all: [B, S, H/CP, D] → [B, S/CP, H, D]  (shard sequence, gather heads)
```

- Simpler to implement than ring
- Requires H to be divisible by CP degree
- All-to-all communication (higher bandwidth but single collective)

## CP vs SP

| Aspect        | SP                                           | CP                                 |
| ------------- | -------------------------------------------- | ---------------------------------- |
| Scope         | Outside TP only                              | Everywhere                         |
| Attention     | Normal (replicated)                          | Ring or Ulysses                    |
| Communication | all_gather + reduce_scatter at TP boundaries | KV ring or all_to_all in attention |
| Use case      | Memory reduction with TP                     | Very long sequences                |

## Combining CP with TP

CP and TP are orthogonal:

- TP: shard weights across `tp` dimension
- CP: shard sequence across `cp` dimension

Mesh example for 8 GPUs with CP=2, TP=4:

```
mesh = init_device_mesh("cuda", (2, 4), ("cp", "tp"))
# Ranks 0,1,2,3 form a TP group (also rank 4,5,6,7)
# Ranks 0,4 form a CP group (also 1,5, 2,6, 3,7)
```

## References

- [Ring Attention Paper](https://arxiv.org/abs/2310.01889)
- [Megatron-Core CP](https://docs.nvidia.com/megatron-core/developer-guide/latest/api-guide/context_parallel.html)
