# Pipeline Parallelism (PP)

Pipeline Parallelism partitions model layers across ranks. Each rank (stage) holds a subset of layers and processes micro-batches in a pipeline fashion.

## Key Concepts

- **Stage**: Contiguous chunk of layers assigned to one rank
- **Micro-batch**: Small batch that flows through the pipeline
- **Bubble**: Idle time at pipeline start/end

## Scheduling Strategies

### GPipe

```
Stage 0: F0 F1 F2 F3 | B3 B2 B1 B0
Stage 1:    F0 F1 F2 F3 | B3 B2 B1 B0
Stage 2:       F0 F1 F2 F3 | B3 B2 B1 B0
Stage 3:          F0 F1 F2 F3 | B3 B2 B1 B0
         ──────────────────────────────────► time
```

- All forwards, then all backwards
- Simple but high activation memory (store all micro-batches)

### 1F1B (One Forward One Backward)

```
Stage 0: F0 F1 F2 F3 B0 F4 B1 F5 B2 B3 B4 B5
Stage 1:    F0 F1 F2 B0 F3 B1 F4 B2 F5 B3 B4 B5
Stage 2:       F0 F1 B0 F2 B1 F3 B2 F4 B3 F5 B4 B5
Stage 3:          F0 B0 F1 B1 F2 B2 F3 B3 F4 B4 F5 B5
```

- Interleave forward/backward
- Lower activation memory (only store in-flight micro-batches)

### Interleaved 1F1B

- Each rank holds multiple non-contiguous chunks
- Reduces bubble by having more stages per rank
- Trade-off: more communication

### DualPipe (DeepSeek)

- Bidirectional scheduling
- Overlaps P2P communication with computation
- Best bubble ratio for large models

## Communication

Pipeline stages communicate via point-to-point:

```python
# Forward: stage N sends activations to stage N+1
if stage < num_stages - 1:
    dist.send(activations, dst=stage + 1)
if stage > 0:
    dist.recv(activations, src=stage - 1)

# Backward: stage N+1 sends gradients to stage N
if stage > 0:
    dist.send(grad, dst=stage - 1)
if stage < num_stages - 1:
    dist.recv(grad, src=stage + 1)
```

## Bubble Ratio

Bubble ratio = (idle time) / (total time)

| Schedule    | Bubble Ratio    |
| ----------- | --------------- |
| GPipe       | (P-1) / M       |
| 1F1B        | (P-1) / M       |
| Interleaved | (P-1) / (M\*V)  |
| DualPipe    | ~(P-1) / (2\*M) |

P = pipeline stages, M = micro-batches, V = virtual stages per rank

## References

- [GPipe Paper](https://arxiv.org/abs/1811.06965)
- [PipeDream (1F1B)](https://arxiv.org/abs/1806.03377)
- [DualPipe (DeepSeek)](https://arxiv.org/abs/2401.10241)
- [TorchTitan Pipeline](https://github.com/pytorch/torchtitan)
