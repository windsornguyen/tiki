# Inference Serving

How LLM inference actually works at the hardware level: memory budgets, parallelism for serving, PagedAttention, continuous batching, and quantization.

This complements the training parallelism notes in `src/tiki/distributed/`. Training and inference share some parallelism concepts (TP, PP, EP) but the memory profile, bottlenecks, and optimization strategies are fundamentally different.

---

## GPU Memory Budget

During inference, GPU memory is consumed by three things:

```
Total GPU Memory = Model Weights + KV Cache + Activation Memory
```

### Model Weights

Deterministic. For a model with P parameters at precision D bytes:

```
Weight Memory = P × D
```

| Model | Params | bf16 (2B) | fp8 (1B) | int4 (0.5B) |
|-------|--------|-----------|----------|-------------|
| Llama 3 8B | 8×10⁹ | 16 GB | 8 GB | 4 GB |
| Gemma 3 27B | 27×10⁹ | 54 GB | 27 GB | 13.5 GB |
| Llama 3 70B | 70×10⁹ | 140 GB | 70 GB | 35 GB |
| Llama 3 405B | 405×10⁹ | 810 GB | 405 GB | 202.5 GB |

### KV Cache

The dominant variable cost. Every token in every active sequence stores key and value projections for every layer and every KV head.

```
KV Cache per token = 2 × n_layers × n_kv_heads × d_head × D
```

- `2` — one K tensor, one V tensor
- `n_layers` — transformer depth
- `n_kv_heads` — KV heads (fewer than query heads when using GQA)
- `d_head` — dimension per head
- `D` — bytes per element

**Grouped-Query Attention (GQA)** is the key optimization here. Instead of n_heads KV pairs, you use n_kv_heads < n_heads, and multiple query heads share the same KV head. This directly reduces KV cache size.

| Model | Layers | KV Heads | d_head | bf16 bytes/token | 4K context, 4 seqs |
|-------|--------|----------|--------|------------------|--------------------|
| Llama 3 8B | 32 | 8 (GQA) | 128 | 131 KB | 2.0 GB |
| Gemma 3 27B | 62 | 16 | 256 | 1,016 KB | 15.9 GB |
| Llama 3 70B | 80 | 8 (GQA) | 128 | 328 KB | 5.1 GB |

The Llama 3 70B has **fewer** KV heads than Gemma 27B despite being a larger model. GQA is why the 70B model's KV cache is smaller per token than the 27B's.

### Activation Memory

Transient memory used during the forward pass. Unlike training, there's no backward pass, so activations aren't retained. Typically 1-3 GB depending on batch size and sequence length. Not the bottleneck.

### Worked Example: Gemma 3 27B on 2× A100 40GB (TP=2)

```
Total GPU memory:              2 × 40 GB = 80 GB
Model weights (bf16):          54 GB      (27 GB/GPU)
Activation overhead:           ~2 GB      (~1 GB/GPU)
Remaining for KV cache:        ~24 GB     (~12 GB/GPU)

KV cache per token:            ~1016 KB   (~508 KB/GPU with TP=2)
Max tokens in KV cache:        ~24,000 tokens total
At max_model_len=8192:         ~3 concurrent sequences
At max_model_len=2048:         ~12 concurrent sequences
```

This is why `--max-model-len` and `--max-num-seqs` in vLLM are critical tuning knobs. They cap KV cache allocation and directly control throughput vs. context length tradeoff.

---

## Inference Parallelism

Training parallelism strategies (TP, PP, EP) apply to inference but with different tradeoffs because the bottleneck shifts from compute to memory bandwidth.

### Why Inference is Memory-Bound

During training, the bottleneck is compute (matmuls on large batches). During inference:

- **Prefill** (processing the prompt): Compute-bound, similar to training. All prompt tokens are processed in parallel.
- **Decode** (generating tokens): Memory-bandwidth-bound. Each new token requires reading the entire model's weights from HBM for a single matmul (batch size ~1 per sequence).

The arithmetic intensity (FLOPs per byte loaded) during decode is extremely low:

```
Prefill:  batch_size × seq_len × 2 FLOPs per weight byte loaded
Decode:   batch_size × 1 × 2 FLOPs per weight byte loaded
```

For a single sequence decoding, you're loading ~54 GB of weights to compute a single token. The A100's HBM bandwidth is ~2 TB/s, so:

```
Time to read weights: 54 GB / 2000 GB/s = 27 ms
Compute: negligible relative to memory transfer
→ ~37 tokens/sec for a single sequence (memory-bound)
```

This is why batching multiple sequences is critical for throughput: you amortize the weight-loading cost across more useful work.

### Tensor Parallelism for Inference

Same mechanics as training TP (column-parallel and row-parallel sharding, see `src/tiki/distributed/tp/README.md`), but the motivation is different:

| Goal in Training | Goal in Inference |
|-------------------|-------------------|
| Fit model + optimizer + gradients | Fit model + KV cache |
| Maximize compute utilization | Maximize memory bandwidth utilization |

TP=2 halves the weight memory per GPU, freeing space for KV cache. It also doubles aggregate HBM bandwidth (2 GPUs reading in parallel), which directly increases decode throughput.

**Communication cost:** all-reduce at every layer. On NVLink (600 GB/s on p4d), this is fast within a node. Across nodes (typically 25-100 Gbps network), TP is prohibitively slow. Rule of thumb:

```
TP within a node: good (NVLink)
TP across nodes: bad (network latency kills decode latency)
```

### Pipeline Parallelism for Inference

Splits layers across GPUs. Unlike training, there's no backward pass, so the pipeline bubble analysis is simpler:

```
GPU 0: layers 0-30   → compute → send activations →
GPU 1: layers 31-61  →                               compute → output
```

**Latency:** additive. Each stage adds its compute time plus one P2P send. For decode (latency-sensitive), PP increases per-token latency.

**Throughput:** with continuous batching, different requests can be at different pipeline stages simultaneously, so throughput doesn't suffer as much.

**When PP makes sense for inference:**
- Model too large for a single node but TP across nodes is too slow
- PP across nodes + TP within nodes is the standard combo for very large models:

```
Node 0: layers 0-39,  TP=8 across 8 GPUs
Node 1: layers 40-79, TP=8 across 8 GPUs
PP=2 between nodes (one P2P send per step)
```

### Expert Parallelism for Inference (MoE)

MoE models (Mixtral, DeepSeek, DBRX) only activate a subset of experts per token. The total parameter count is huge but the active parameter count is much smaller:

```
DeepSeek V3: 671B total params, ~37B active per token
Mixtral 8x7B: 46.7B total params, ~12.9B active per token
```

EP distributes experts across GPUs. Communication is all-to-all to route tokens to the correct expert's GPU. For inference, this means:

- Weight memory is sharded (each GPU holds fewer experts)
- Active compute per token is small (only 1-2 experts fire)
- Communication is proportional to tokens routed off-GPU

vLLM handles EP automatically for supported MoE architectures.

---

## PagedAttention

The core innovation in vLLM. Solves the KV cache memory fragmentation problem.

### The Problem

Without PagedAttention, KV cache is allocated as contiguous tensors per sequence:

```python
# Naive allocation
kv_cache = torch.empty(max_num_seqs, max_model_len, 2, n_layers, n_kv_heads, d_head)
```

If `max_model_len=8192` but a sequence only uses 100 tokens, 98.8% of that allocation is wasted. Multiply by concurrent sequences and most GPU memory is allocated but unused.

You can't just allocate dynamically because:
1. CUDA memory allocation is expensive (kernel calls)
2. Variable-length tensors fragment GPU memory
3. Attention kernels expect known memory layouts

### Virtual Memory Analogy

PagedAttention solves this the same way operating systems solve physical memory fragmentation: **paging**.

| OS Concept | PagedAttention Equivalent |
|------------|--------------------------|
| Physical page frame | KV cache block (fixed-size, e.g. 16 tokens) |
| Virtual address space | Logical sequence position |
| Page table | Block table (maps sequence position → physical block) |
| Page fault | Block allocation (allocate on demand as sequence grows) |
| Copy-on-write | Shared prefix blocks (fork without copying) |

### Block Structure

KV cache is divided into fixed-size **blocks**. Each block holds KV pairs for a fixed number of tokens (default 16):

```
Block size: 16 tokens
Block memory: 16 × 2 × n_kv_heads × d_head × D bytes

For Gemma 27B (bf16): 16 × 1016 KB ≈ 15.9 MB per block
```

A **block table** maps each sequence's logical token positions to physical block indices:

```
Block pool (physical):
  Block 0: [KV for tokens 0-15 of seq A]
  Block 1: [KV for tokens 0-15 of seq B]
  Block 2: [KV for tokens 16-31 of seq A]
  Block 3: [empty]
  Block 4: [KV for tokens 16-31 of seq B]
  Block 5: [empty]
  ...

Block table (logical → physical):
  Sequence A: [0, 2]        → tokens 0-31 across blocks 0 and 2
  Sequence B: [1, 4]        → tokens 0-31 across blocks 1 and 4
  Free list:  [3, 5, ...]   → available for new tokens
```

### Attention Kernel

The attention kernel is modified to read K/V from non-contiguous blocks using the block table:

```python
# Pseudocode for paged attention kernel
def paged_attention(query, block_table, kv_cache, seq_len):
    output = zeros_like(query)
    for block_idx in range(ceil(seq_len / block_size)):
        physical_block = block_table[block_idx]
        k_block = kv_cache.k[physical_block]  # [block_size, n_heads, d_head]
        v_block = kv_cache.v[physical_block]

        # Standard attention on this block
        attn_weights = query @ k_block.T / sqrt(d_head)
        # (handle causal mask for last block)
        output += softmax(attn_weights) @ v_block
    return output
```

In practice, this is a custom CUDA kernel that fuses the block-table lookup with the attention computation. vLLM provides two variants:

- **Paged Attention V1**: Each thread block processes one query head against all KV blocks
- **Paged Attention V2**: Splits KV blocks across thread blocks, then reduces (better for long sequences)

### Copy-on-Write

When two sequences share a prefix (e.g. same system prompt), they share physical KV blocks:

```
Sequence A (system prompt + user msg 1): [0, 1, 2, 3]
Sequence B (system prompt + user msg 2): [0, 1, 4, 5]
                                          ^^^^
                                          shared blocks
```

Blocks 0 and 1 contain the system prompt's KV cache and are referenced by both sequences. No duplication. When a shared block needs modification (a sequence diverges), it's copied on write — just like OS CoW pages.

This is especially powerful for:
- Beam search (beams share prefix, diverge at the end)
- Parallel sampling (same prompt, different completions)
- Chat with shared system prompts across users

### Prefix Caching

vLLM can hash block contents and maintain a cache. If a new request's prefix matches a cached block hash, the cached KV is reused without recomputation:

```
Request 1: "You are a helpful assistant. User: What is 2+2?"
  → Computes KV for all tokens, caches blocks for "You are a helpful assistant."

Request 2: "You are a helpful assistant. User: What is the capital of France?"
  → Hash match on prefix blocks → skip prefill for shared prefix
  → Only compute KV for the new suffix
```

This gives free prefill speedup for workloads with common system prompts.

### Memory Efficiency

| Allocation Strategy | Waste |
|---------------------|-------|
| Naive (contiguous, max length) | ~60-80% |
| PagedAttention | <4% (only last block of each sequence may be partially filled) |

The ~4% comes from internal fragmentation: the last block of each sequence is partially filled (on average, half a block wasted per sequence).

---

## Continuous Batching

Traditional batching waits for all sequences in a batch to finish before starting new ones. Continuous batching (also called "iteration-level scheduling") is more fine-grained.

### Static Batching (Naive)

```
Time →
Seq A: [████████████████████████████]  (long response)
Seq B: [████████]                       (short response)
Seq C: [████████████]                   (medium response)
        ↑                           ↑
        Batch starts                Batch ends (must wait for longest)

GPU utilization: low after B and C finish
```

### Continuous Batching

```
Time →
Seq A: [████████████████████████████]
Seq B: [████████]
Seq C: [████████████]
Seq D:           [████████████████]     ← starts as soon as B finishes
Seq E:                [████████████]    ← starts as soon as C finishes

GPU stays busy: new sequences fill in as old ones complete
```

At each decode step, the scheduler:
1. Checks which sequences have finished (EOS or max length)
2. Evicts finished sequences, frees their KV blocks
3. Admits waiting sequences from the queue
4. Runs one decode step for all active sequences

### Prefill-Decode Disaggregation

Prefill (processing the prompt) is compute-bound. Decode (generating tokens) is memory-bound. Mixing them in the same batch is suboptimal because:

- Prefill wants large batch sizes to saturate compute
- Decode wants to minimize latency per token

Advanced systems (Sarathi, Splitwise) separate prefill and decode onto different GPUs or schedule them in separate phases. vLLM uses "chunked prefill" to break long prefills into chunks that interleave with decode steps, preventing prefill from blocking decode latency.

---

## Quantization for Serving

Quantization reduces weight precision to serve larger models on less GPU memory, at the cost of some quality.

### Weight-Only Quantization

Only weights are quantized. Activations remain in fp16/bf16. The dequantization happens during the matmul.

| Method | Bits | How It Works | Quality Impact |
|--------|------|--------------|----------------|
| **FP8** (W8A8) | 8 | Per-tensor or per-channel scaling factor | Minimal. Native on H100, emulated on A100 |
| **GPTQ** | 4 | Post-training: minimize `\|\|Wx - Q(W)x\|\|` layer by layer | Small for 7B+, noticeable for small models |
| **AWQ** | 4 | Activation-aware: protect "salient" weight channels | Slightly better than GPTQ |
| **SmoothQuant** | 8 | Migrate quantization difficulty from activations to weights | Good for W8A8 |
| **GGUF** | 2-8 | Per-block quantization with multiple schemes | Varies; Q4_K_M is the sweet spot |

### Memory Savings

For a 70B model:

```
bf16:    70B × 2 bytes = 140 GB  →  4× A100 40GB (TP=4), tight on KV cache
fp8:     70B × 1 byte  =  70 GB  →  2× A100 40GB (TP=2), room for KV cache
int4:    70B × 0.5 byte =  35 GB  →  1× A100 40GB, plenty of KV headroom
```

Quantization is effectively free parallelism: it "creates" GPU memory the same way TP does (by reducing per-GPU weight footprint), but without any communication overhead.

### vLLM Quantization Support

```bash
# Serve an AWQ-quantized model
vllm serve TheBloke/Llama-2-70B-AWQ --quantization awq --dtype float16

# Serve a GPTQ model
vllm serve TheBloke/Llama-2-70B-GPTQ --quantization gptq

# FP8 (requires compatible hardware or emulation)
vllm serve model --quantization fp8
```

---

## Speculative Decoding

Uses a small "draft" model to predict multiple tokens, then verifies them in parallel with the large "target" model. Exploits the fact that verification (parallel) is cheaper than sequential generation.

### How It Works

```
1. Draft model generates K candidate tokens:     t1, t2, t3, t4, t5
2. Target model verifies all K tokens in one forward pass (parallel)
3. Accept tokens that match target model's distribution
4. Reject from first mismatch, resample

Example:
  Draft:   "The cat sat on the"  →  [mat, and, looked, around, .]
  Target:  accepts [mat, and, looked] → rejects "around" → resamples "at"
  Result:  4 tokens verified in 1 target forward pass instead of 4
```

### Speedup

```
Speedup ≈ K × acceptance_rate / (1 + K × draft_cost / target_cost)
```

Where:
- K = speculation length (typically 3-5)
- acceptance_rate = fraction of draft tokens accepted (~0.7-0.9 for a good draft model)
- draft_cost / target_cost = ratio of draft to target model forward pass time

Typical speedup: 1.5-2.5× for well-matched draft/target pairs.

### vLLM Speculative Decoding

```bash
# Use a separate draft model
vllm serve large-model --speculative-model small-model --num-speculative-tokens 5

# Use Medusa heads (same model, extra prediction heads)
vllm serve model --speculative-model [medusa]
```

---

## Putting It All Together: Serving Decision Tree

```
Q: Does the model fit on 1 GPU in bf16?
├── Yes → TP=1, maximize KV cache for throughput
└── No
    ├── Q: Does it fit with quantization (fp8/int4)?
    │   ├── Yes → Quantize, TP=1
    │   └── No
    │       ├── Q: Serving within one node?
    │       │   ├── Yes → TP=N (N GPUs, NVLink)
    │       │   └── No → PP across nodes + TP within nodes
    │       └── Q: MoE model?
    │           └── Yes → EP across GPUs, TP within expert groups

Q: Need to maximize throughput?
├── Increase --max-num-seqs (more concurrent sequences)
├── Use continuous batching (vLLM default)
├── Enable prefix caching (--enable-prefix-caching)
└── Consider speculative decoding for latency

Q: Need to minimize latency?
├── Minimize TP (less communication)
├── Reduce --max-model-len (faster attention)
├── Use speculative decoding
└── Chunked prefill to prevent prefill blocking decode
```

---

## Hardware Reference

| GPU | HBM | HBM Bandwidth | FP16 TFLOPS | NVLink | Notes |
|-----|-----|---------------|-------------|--------|-------|
| A100 40GB | 40 GB | 1,555 GB/s | 312 | 600 GB/s (NVSwitch) | p4d.24xlarge (8×) |
| A100 80GB | 80 GB | 2,039 GB/s | 312 | 600 GB/s (NVSwitch) | p4de.24xlarge (8×) |
| H100 SXM | 80 GB | 3,350 GB/s | 990 | 900 GB/s (NVSwitch) | p5.48xlarge (8×) |
| H200 | 141 GB | 4,800 GB/s | 990 | 900 GB/s (NVSwitch) | — |
| L40S | 48 GB | 864 GB/s | 362 | None (PCIe) | g6e instances |
| T4 | 16 GB | 300 GB/s | 65 | None (PCIe) | g4dn (inference budget) |

Memory bandwidth is the primary determinant of decode throughput for memory-bound inference. The H100's 3.35 TB/s vs. A100's 1.55 TB/s means ~2× faster per-token decode, independent of the compute advantage.

---

## References

- [vLLM Paper: Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180)
- [Continuous Batching (Orca)](https://www.usenix.org/conference/osdi22/presentation/yu)
- [Speculative Decoding](https://arxiv.org/abs/2211.17192)
- [Sarathi: Efficient LLM Inference with Chunked Prefills](https://arxiv.org/abs/2308.16369)
- [AWQ: Activation-aware Weight Quantization](https://arxiv.org/abs/2306.00978)
- [GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers](https://arxiv.org/abs/2210.17323)
- [FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness](https://arxiv.org/abs/2205.14135)
- [FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning](https://arxiv.org/abs/2307.08691)
