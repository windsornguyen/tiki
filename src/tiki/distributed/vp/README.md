# Vocabulary Parallelism (VP)

Vocabulary Parallelism shards the embedding and LM head layers along the vocabulary dimension. Critical for large vocabularies (100K+).

## Why VP?

For a 100K vocab model with d=4096:

- Embedding: 100K × 4096 = 1.6GB (float32)
- LM Head: 4096 × 100K = 1.6GB (float32)
- Total: 3.2GB just for input/output layers

VP shards this across ranks.

## Sharding Strategy

### Embedding

```
Full:    [vocab_size, hidden_dim]
Sharded: [vocab_size/N, hidden_dim] per rank

Rank 0: embeddings for tokens [0, vocab/N)
Rank 1: embeddings for tokens [vocab/N, 2*vocab/N)
...
```

Forward:

1. Receive token IDs (some may be out of this rank's range)
2. Look up local embeddings (zeros for out-of-range)
3. all_reduce to sum contributions

### LM Head

```
Full:    [hidden_dim, vocab_size]
Sharded: [hidden_dim, vocab_size/N] per rank

Each rank computes logits for its vocab shard
```

Forward:

1. Compute local logits: `hidden @ weight_local`
2. For loss: use parallel cross-entropy
3. For inference: all_gather logits (or sample locally with careful handling)

## Parallel Cross-Entropy

Computing cross-entropy loss without materializing full vocab logits:

```python
def parallel_cross_entropy(local_logits, targets, group):
    # local_logits: [B, S, vocab/N]
    # targets: [B, S] (token IDs)

    # 1. Find global max for numerical stability
    local_max = local_logits.max(dim=-1, keepdim=True).values
    global_max = all_reduce(local_max, op=MAX, group=group)

    # 2. Compute exp(logits - max) locally
    local_exp = (local_logits - global_max).exp()

    # 3. Sum of exp across all vocab
    local_sum = local_exp.sum(dim=-1, keepdim=True)
    global_sum = all_reduce(local_sum, op=SUM, group=group)

    # 4. Log-softmax = logits - max - log(sum)
    log_probs = local_logits - global_max - global_sum.log()

    # 5. Gather target log-probs (only some targets are local)
    # ... handle which rank has which target

    return -log_probs[targets].mean()
```

## VP + TP

VP often shares the same process group as TP:

```python
mesh = init_device_mesh("cuda", (dp, tp), ("dp", "tp"))
# VP uses tp dimension
feature = VPFeature(mesh=mesh, vp_dim="tp")
```

This means embedding/head are sharded the same way as other TP layers.

## References

- [VP Scheduling Paper](https://arxiv.org/pdf/2411.05288)
- [Megatron-LM Embedding TP](https://github.com/NVIDIA/Megatron-LM)
