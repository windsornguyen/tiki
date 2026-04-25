# tiki TODO

A monolithic PyTorch training repo for personal use. Reference: [torchtitan](https://github.com/pytorch/torchtitan).

---

## Architecture

**Core pattern**: Feature registry + `ExitStack` + mesh-aware features.

- "Install-once" features (AMP, compile, FSDP2, TP, PP, etc.) → context managers composed via `ExitStack`
- Per-iteration stateful logic (gradient accumulation, autocast) → explicit helpers/classes
- `DeviceMesh` manages multi-dim meshes for composing parallelisms

```
           TP axis →
PP stage 0  [ r0  r1 ]   DP0
PP stage 1  [ r2  r3 ]   DP0
PP stage 0  [ r4  r5 ]   DP1
PP stage 1  [ r6  r7 ]   DP1
           ↑
          PP axis     (EP/CP/VP add axes or reuse TP/seq groups)
```

---

## 7D Parallelism

| Dim          | What it does                                                                                                                                   | When to use                                    |
| ------------ | ---------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------- |
| **DP/FSDP2** | Shard params/states across replicas; each rank sees a data shard. ZeRO-3 but PyTorch-native. FSDP2 = per-param sharding + sharded state_dicts. | Default. Always on unless single-GPU.          |
| **TP**       | Split big matrices/attn projections across ranks inside a layer; all-reduces/all-gathers glue partials.                                        | Single-GPU memory or FLOPs bottleneck.         |
| **Async TP** | TP but overlaps communication with compute.                                                                                                    | When TP comm is the bottleneck.                |
| **SP**       | Split work along sequence dim to reduce activation memory; balances non-TP parts.                                                              | Required when combining EP+TP. Long sequences. |
| **PP**       | Partition layers into stages; micro-batch to keep stages busy. DualPipe overlaps fwd/bwd to reduce bubbles.                                    | Very large models that don't fit in DP.        |
| **CP**       | Shard _all_ activations along sequence (not just limited ops like SP). Attention is the special case.                                          | Long context windows.                          |
| **EP**       | MoE: route tokens to experts spread across ranks. If using with TP, _must_ enable SP.                                                          | MoE architectures.                             |
| **VP**       | Shard embedding/LM-head along vocab dim. Parallel cross-entropy.                                                                               | Massive vocab, memory-bound output layers.     |

### Implementation status

- [ ] **DP/FSDP2** – `fully_shard()` with per-param sharding
- [ ] **TP** – DTensor + shard specs (follow [PyTorch TP tutorial](https://docs.pytorch.org/tutorials/intermediate/TP_tutorial.html))
- [ ] **Async TP** – TorchTitan has impl/discussion
- [ ] **SP** – Required for EP+TP; Megatron-style
- [ ] **PP** – Stage partitioning + microbatch scheduler
- [ ] **DualPipe** – DeepSeek's bidirectional PP schedule
- [ ] **CP** – Megatron-Core style; partition all activations along seq
- [ ] **EP** – MoE routing + expert sharding
- [ ] **VP** – Split embeddings/LM-head + parallel CE loss ([paper](https://arxiv.org/pdf/2411.05288))
- [ ] **DeviceMesh** – `DeviceMesh(["dp", "tp", "pp", "ep", "cp", "vp"])` abstraction

### Answered questions

**Q: Latency cost for small models (<8B)?**

Favor DP/FSDP2 (+AMP/compile/checkpointing). Turn on TP/PP only when single-GPU memory or math is the limiter, or for long context (then SP/CP help). Extra all-reduce/all-gather and pipeline scheduling can _hurt_ wall-clock on PCIe-only boxes or small batch/seq regimes.

**Q: Can parallelisms be simultaneously composed?**

Yes. Compose by axes in DeviceMesh. Within each PP stage, run CP on inputs; inside each stage's FFN, route EP and (if also using TP) enable SP per Megatron's constraint. Async-TP is viable where supported.

---

## Training infrastructure

- [ ] **Float8 training** – TorchTitan has utilities
- [ ] **Compiled autograd** – PyTorch 2.4+; route through `torch.compile`/AOTAutograd
- [ ] **Selective activation checkpointing** – not just full checkpointing; TorchTitan has this
- [ ] **Meta device initialization** – TorchTitan has this
- [ ] **ShardedGradScaler** for FSDP2 – status evolving; track PyTorch issues
- [ ] **FSDP2 selective wrapping** – user-editable module allowlist; `fully_shard` only there
- [ ] Revisit **dataloader** – check TorchTitan's approach
- [ ] Monarch Actors / TorchForge
- [ ] PagedAttention inference engine

---

## Checkpointing

- [ ] **Robust checkpoint manager** – TorchTitan has distributed checkpointing
- [ ] **Async checkpointing** – TorchTitan has this
- [ ] Checkpoint format compatibility (safetensors, sharded state_dict)

---

## Monitoring & logging

- [ ] **Color printing**
- [ ] **Enhanced logging** – TorchTitan style
- [ ] **GPU utilization tracking** – TorchTitan style
- [ ] **MFU/TFLOPs calculation** – TorchTitan has this
- [ ] **torch.profiler** integration – TorchTitan has hooks
- [ ] **Memory profiler** integration – TorchTitan has hooks

---

## Tokenizer & data

- [ ] **Local tiktoken class** – consider `torchtune`'s `TikTokenBaseTokenizer` as pattern
- [ ] Custom **special tokens** support
- [ ] Our own tokenizer files

---

## Ecosystem

- [ ] Add model to **HuggingFace** – [guide](https://huggingface.co/docs/transformers/en/add_new_model) (non-trivial; budget time)

---

## TorchTitan pieces to lift

TorchTitan already has most of what we need. Mirror as pluggable features:

- [ ] MFU/TFLOPs logging
- [ ] GPU/memory profiling hooks
- [ ] Float8 training utilities
- [ ] Meta-init
- [ ] Selective/full activation checkpointing
- [ ] Distributed checkpointing
- [ ] Context parallel
- [ ] Async checkpointing
- [ ] TOML configs

---

## References

- [PyTorch FSDP2](https://docs.pytorch.org/docs/stable/fsdp.html)
- [PyTorch TP Tutorial](https://docs.pytorch.org/tutorials/intermediate/TP_tutorial.html)
- [PyTorch DeviceMesh](https://docs.pytorch.org/tutorials/recipes/distributed_device_mesh.html)
- [PyTorch Compiled Autograd](https://docs.pytorch.org/tutorials/intermediate/compiled_autograd_tutorial.html)
- [NeMo Parallelisms](https://docs.nvidia.com/nemo-framework/user-guide/24.09/nemotoolkit/features/parallelisms.html)
- [Megatron-Core CP](https://docs.nvidia.com/megatron-core/developer-guide/latest/api-guide/context_parallel.html)
- [Megatron-LM](https://github.com/NVIDIA/Megatron-LM)
- [TorchTitan](https://github.com/pytorch/torchtitan)
- [Megatron slides (TP/PP)](https://minjiazhang.github.io/courses/sp24-resource/Megatron-LM.pdf)
- [VP paper](https://arxiv.org/pdf/2411.05288)
