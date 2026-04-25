# Distributed Primitives

PyTorch's `torch.distributed` provides the building blocks for distributed training. This reference covers each primitive with concrete examples.

## Setup

All examples assume this initialization:

```python
import torch
import torch.distributed as dist

dist.init_process_group(backend="nccl")  # or "gloo" for CPU
rank = dist.get_rank()
world_size = dist.get_world_size()
```

Run with:

```bash
torchrun --nproc_per_node=4 your_script.py
```

### Backend Selection

| Backend | Device   | Use Case                    |
| ------- | -------- | --------------------------- |
| `nccl`  | CUDA     | GPU training (fastest)      |
| `gloo`  | CPU/CUDA | CPU training, Mac, fallback |
| `mpi`   | CPU/CUDA | HPC clusters with MPI       |

Check availability:

```python
dist.is_nccl_available()  # True if NCCL is built
dist.is_gloo_available()  # True if Gloo is built
dist.is_initialized()     # True if init_process_group was called
```

---

## Collective Operations

### all_reduce

Reduces tensors across all ranks. Every rank gets the same result.

```python
tensor = torch.tensor([rank + 1.0], device="cuda")
dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
# All ranks: tensor([10.0])  (1+2+3+4)
```

**Use case:** Gradient synchronization in DDP. After backward pass, all ranks must have identical gradients.

```python
# DDP gradient sync (simplified)
for param in model.parameters():
    dist.all_reduce(param.grad, op=dist.ReduceOp.AVG)
```

### reduce_scatter

Reduces, then scatters chunks to each rank. Each rank gets a different piece.

```python
input = torch.tensor([1.0, 2.0, 3.0, 4.0], device="cuda")  # Same on all ranks
output = torch.empty(1, device="cuda")

dist.reduce_scatter_tensor(output, input, op=dist.ReduceOp.SUM)
# rank 0: tensor([4.0])   (1+1+1+1)
# rank 1: tensor([8.0])   (2+2+2+2)
# rank 2: tensor([12.0])  (3+3+3+3)
# rank 3: tensor([16.0])  (4+4+4+4)
```

**Use case:** FSDP gradient reduction. Reduces gradients and shards them in one operation. More efficient than separate reduce + scatter.

### all_gather

Each rank contributes a tensor. All ranks receive the concatenated result.

```python
local = torch.tensor([rank], device="cuda")
gathered = torch.empty(world_size, device="cuda")

dist.all_gather_into_tensor(gathered, local)
# All ranks: tensor([0, 1, 2, 3])
```

**Use case:** FSDP parameter unsharding. Before forward pass, gather sharded weights from all ranks.

```python
# FSDP unshard (simplified)
full_weight = torch.empty(world_size * shard_size, device="cuda")
dist.all_gather_into_tensor(full_weight, sharded_weight)
```

### reduce

Reduces tensors. Only the destination rank receives the result.

```python
tensor = torch.tensor([rank + 1.0], device="cuda")
dist.reduce(tensor, dst=0, op=dist.ReduceOp.SUM)
# rank 0: tensor([10.0])
# rank 1-3: unchanged
```

**Use case:** Aggregating metrics to rank 0 for logging. Avoids redundant data on other ranks.

### broadcast

One rank sends. All ranks receive.

```python
tensor = torch.tensor([42.0], device="cuda") if rank == 0 else torch.empty(1, device="cuda")
dist.broadcast(tensor, src=0)
# All ranks: tensor([42.0])
```

**Use case:** Sharing initial weights from rank 0. Distributing hyperparameters. Synchronizing random seeds.

### scatter / gather

**Scatter:** Source rank distributes different chunks to each rank.

```python
if rank == 0:
    chunks = [torch.tensor([i], device="cuda") for i in range(world_size)]
else:
    chunks = None
output = torch.empty(1, device="cuda")

dist.scatter(output, scatter_list=chunks, src=0)
# rank 0: tensor([0])
# rank 1: tensor([1])
# rank 2: tensor([2])
# rank 3: tensor([3])
```

**Gather:** Destination rank collects tensors from all ranks.

```python
tensor = torch.tensor([rank], device="cuda")
if rank == 0:
    gathered = [torch.empty(1, device="cuda") for _ in range(world_size)]
else:
    gathered = None

dist.gather(tensor, gather_list=gathered, dst=0)
# rank 0: gathered = [tensor([0]), tensor([1]), tensor([2]), tensor([3])]
```

**Use case:** Distributing dataset shards. Collecting predictions for evaluation.

### all_to_all

Personalized exchange. Each rank sends different data to each other rank.

```python
# Each rank prepares 4 tensors, one for each destination
input_list = [torch.tensor([rank * 10 + i], device="cuda") for i in range(world_size)]
output_list = [torch.empty(1, device="cuda") for _ in range(world_size)]

dist.all_to_all(output_list, input_list)
# rank 0 receives: [tensor([0]), tensor([10]), tensor([20]), tensor([30])]
# rank 1 receives: [tensor([1]), tensor([11]), tensor([21]), tensor([31])]
```

Single-tensor version with splits:

```python
input = torch.tensor([0, 1, 2, 3], device="cuda")
output = torch.empty(4, device="cuda")

dist.all_to_all_single(output, input)
# Each rank gets one element from each other rank
```

**Use case:** Expert routing in Mixture-of-Experts. Tokens routed to different experts on different ranks.

### barrier

Synchronization point. All ranks wait until every rank reaches the barrier.

```python
dist.barrier()
```

**Use case:** Ensuring all ranks finished initialization before training. Synchronizing file I/O.

Barriers are expensive. Use sparingly.

### monitored_barrier

Barrier with timeout and error reporting. When a rank hangs, tells you which one.

```python
dist.monitored_barrier(timeout=timedelta(seconds=30))
```

**Use case:** Debugging distributed hangs. In production, identifies the stuck rank instead of hanging forever.

---

## Coalesced Operations

Batch multiple tensors into a single collective. Reduces kernel launch overhead.

### all_reduce_coalesced

```python
tensors = [torch.randn(100, device="cuda") for _ in range(10)]
dist.all_reduce_coalesced(tensors, op=dist.ReduceOp.SUM)
```

**Use case:** Reducing many small gradient tensors. DDP uses this internally for gradient bucketing.

### all_gather_coalesced

```python
input_tensors = [torch.randn(100, device="cuda") for _ in range(10)]
output_lists = [[torch.empty(100, device="cuda") for _ in range(world_size)] for _ in range(10)]

dist.all_gather_coalesced(output_lists, input_tensors)
```

**Use case:** Gathering multiple parameter shards efficiently in FSDP.

---

## Object Collectives

Send Python objects (dicts, lists, strings) instead of tensors. Objects are pickled, transferred, and unpickled.

### broadcast_object_list

```python
if rank == 0:
    objects = [{"lr": 0.001, "epochs": 10}, "config_v2"]
else:
    objects = [None, None]

dist.broadcast_object_list(objects, src=0)
# All ranks: [{"lr": 0.001, "epochs": 10}, "config_v2"]
```

**Use case:** Broadcasting hyperparameters, config dicts, or metadata from rank 0.

### all_gather_object

```python
local_metrics = {"loss": 0.5, "rank": rank}
gathered = [None] * world_size

dist.all_gather_object(gathered, local_metrics)
# All ranks: [{"loss": 0.5, "rank": 0}, {"loss": 0.5, "rank": 1}, ...]
```

**Use case:** Gathering metrics from all ranks for logging. Collecting validation results.

### gather_object / scatter_object_list

```python
# Gather to rank 0
local_result = {"rank": rank, "accuracy": 0.95}
if rank == 0:
    gathered = [None] * world_size
else:
    gathered = None

dist.gather_object(local_result, gathered, dst=0)
# rank 0: [{"rank": 0, ...}, {"rank": 1, ...}, ...]
```

```python
# Scatter from rank 0
if rank == 0:
    objects = [f"task_{i}" for i in range(world_size)]
else:
    objects = None
output = [None]

dist.scatter_object_list(output, objects, src=0)
# rank 0: ["task_0"], rank 1: ["task_1"], ...
```

**Use case:** Distributing work assignments. Collecting heterogeneous results.

### send_object_list / recv_object_list

```python
if rank == 0:
    dist.send_object_list([{"data": "hello"}], dst=1)
elif rank == 1:
    objects = [None]
    dist.recv_object_list(objects, src=0)
    # objects = [{"data": "hello"}]
```

**Use case:** P2P transfer of metadata in pipeline parallelism. Sending model configs between stages.

---

## Point-to-Point Operations

### send / recv (Blocking)

```python
if rank == 0:
    tensor = torch.tensor([1, 2, 3], device="cuda")
    dist.send(tensor, dst=1)
elif rank == 1:
    tensor = torch.empty(3, device="cuda")
    dist.recv(tensor, src=0)
    # tensor([1, 2, 3])
```

**Use case:** Pipeline parallelism. Stage N sends activations to stage N+1.

### isend / irecv (Non-blocking)

Returns a `Work` object. Call `.wait()` to block until complete.

```python
if rank == 0:
    tensor = torch.tensor([1, 2, 3], device="cuda")
    req = dist.isend(tensor, dst=1)
    # Do other work here
    req.wait()
elif rank == 1:
    tensor = torch.empty(3, device="cuda")
    req = dist.irecv(tensor, src=0)
    req.wait()
```

**Use case:** Overlapping communication with computation in pipeline parallelism.

### batch_isend_irecv

Batch multiple P2P operations for efficiency.

```python
ops = []
if rank == 0:
    send_tensor = torch.tensor([1, 2, 3], device="cuda")
    recv_tensor = torch.empty(3, device="cuda")
    ops.append(dist.P2POp(dist.isend, send_tensor, 1))
    ops.append(dist.P2POp(dist.irecv, recv_tensor, 1))
elif rank == 1:
    send_tensor = torch.tensor([4, 5, 6], device="cuda")
    recv_tensor = torch.empty(3, device="cuda")
    ops.append(dist.P2POp(dist.isend, send_tensor, 0))
    ops.append(dist.P2POp(dist.irecv, recv_tensor, 0))

reqs = dist.batch_isend_irecv(ops)
for req in reqs:
    req.wait()
```

**Use case:** Bidirectional communication in pipeline parallelism. Send activations forward, receive gradients backward.

---

## Reduce Operations

```python
from torch.distributed import ReduceOp

ReduceOp.SUM       # Sum across ranks
ReduceOp.PRODUCT   # Element-wise product
ReduceOp.MIN       # Element-wise minimum
ReduceOp.MAX       # Element-wise maximum
ReduceOp.AVG       # Average (requires NCCL 2.10+)
ReduceOp.PREMUL_SUM  # Multiply by scalar, then sum
```

`AVG` is preferred for gradient averaging. Avoids separate division.

`PREMUL_SUM` is useful for gradient scaling in mixed precision:

```python
# Scale gradients before reduction
dist.all_reduce(grad, op=dist.ReduceOp.PREMUL_SUM(1.0 / world_size))
```

---

## Process Groups

Subsets of ranks that communicate independently.

```python
# Create a group with ranks 0 and 1
group_01 = dist.new_group(ranks=[0, 1])

# Create a group with ranks 2 and 3
group_23 = dist.new_group(ranks=[2, 3])

# Operations within the group
if rank in [0, 1]:
    tensor = torch.tensor([rank], device="cuda")
    dist.all_reduce(tensor, group=group_01)
    # ranks 0,1: tensor([1])  (0+1)
```

**Use case:** Hybrid parallelism. Data parallel groups communicate gradients. Tensor parallel groups communicate activations.

### DeviceMesh

Higher-level abstraction for multi-dimensional process groups.

```python
from torch.distributed.device_mesh import init_device_mesh

# 2D mesh: 2 rows (DP), 4 columns (TP)
mesh = init_device_mesh("cuda", (2, 4), mesh_dim_names=("dp", "tp"))

dp_group = mesh.get_group("dp")  # Process group for data parallelism
tp_group = mesh.get_group("tp")  # Process group for tensor parallelism
```

**Use case:** Combining FSDP (shards across DP dimension) with tensor parallelism (shards across TP dimension).

### new_subgroups

Creates subgroups by splitting ranks evenly.

```python
# 8 ranks split into 4 groups of 2
subgroup, group_rank = dist.new_subgroups(group_size=2)
# Ranks 0,1 in group 0; ranks 2,3 in group 1; etc.
```

**Use case:** Creating data parallel groups across nodes, tensor parallel groups within nodes.

### destroy_process_group

Cleans up process group resources.

```python
dist.destroy_process_group(group)  # Destroy specific group
dist.destroy_process_group()       # Destroy all groups (call at end of training)
```

**Use case:** Cleanup before exit. Required for proper resource release.

---

## Rank Utilities

### get_group_rank / get_global_rank

Convert between global ranks and group-local ranks.

```python
# Global rank 5 might be rank 1 within its subgroup
group_rank = dist.get_group_rank(subgroup, global_rank=5)
global_rank = dist.get_global_rank(subgroup, group_rank=1)
```

**Use case:** Addressing ranks correctly when using subgroups.

### get_process_group_ranks

Get all global ranks in a process group.

```python
ranks = dist.get_process_group_ranks(subgroup)
# e.g., [4, 5, 6, 7] for a subgroup
```

### get_node_local_rank

Get rank within the current node (0 to GPUs_per_node - 1).

```python
local_rank = dist.get_node_local_rank()
torch.cuda.set_device(local_rank)
```

**Use case:** Setting the correct GPU for each process. Required for multi-GPU nodes.

---

## Functional Collectives

`torch.compile`-friendly versions. Return new tensors instead of in-place modification.

```python
from torch.distributed._functional_collectives import (
    all_gather_tensor,
    reduce_scatter_tensor,
    all_reduce,
)

# Returns a new tensor
gathered = all_gather_tensor(local_tensor, gather_dim=0, group=pg)
```

Use these when:

- Your code runs under `torch.compile`
- You need the graph to trace through collective operations

---

## Parallelism Patterns

| Parallelism           | Primitives                                    | Data Movement                           |
| --------------------- | --------------------------------------------- | --------------------------------------- |
| **DDP**               | `all_reduce`                                  | Sync gradients                          |
| **FSDP**              | `all_gather` + `reduce_scatter`               | Unshard weights, shard gradients        |
| **Tensor Parallel**   | `all_reduce` or `all_gather`/`reduce_scatter` | Depends on partitioning strategy        |
| **Pipeline Parallel** | `send`/`recv`, `batch_isend_irecv`            | Forward activations, backward gradients |
| **MoE**               | `all_to_all`                                  | Route tokens to experts                 |
| **Sequence Parallel** | `all_gather` + `reduce_scatter`               | Gather sequence, scatter sequence       |

---

## Performance

### Overlap Communication

Use async operations and separate CUDA streams:

```python
comm_stream = torch.cuda.Stream()

# Start communication in background
with torch.cuda.stream(comm_stream):
    dist.all_reduce(tensor, async_op=True)

# Compute on default stream
compute_result = some_heavy_computation()

# Sync before using tensor
comm_stream.synchronize()
```

### Bucket Gradients

Small tensors have high overhead. Fuse into larger buffers:

```python
# Bad: many small all-reduces
for param in model.parameters():
    dist.all_reduce(param.grad)

# Good: one large all-reduce (DDP does this automatically)
flat_grads = torch.cat([p.grad.view(-1) for p in model.parameters()])
dist.all_reduce(flat_grads)
```

### Avoid Barriers

Implicit synchronization is expensive. NCCL collectives already synchronize. Don't add extra barriers.

### Use AVG

`ReduceOp.AVG` is a single operation. `SUM` followed by division is two.

---

## Complexity Reference

| Collective       | Data Movement per Rank | Notes                         |
| ---------------- | ---------------------- | ----------------------------- |
| `all_reduce`     | 2×(N-1)/N × size       | Ring algorithm                |
| `all_gather`     | (N-1)/N × size         | Each rank sends to all others |
| `reduce_scatter` | (N-1)/N × size         | Reduce + scatter in one       |
| `broadcast`      | size                   | One sender, N-1 receivers     |
| `all_to_all`     | Up to N² messages      | Worst case: full exchange     |

N = world size.

For large tensors, `all_gather` + `reduce_scatter` approaches 2× bandwidth cost of `all_reduce`. This is why FSDP trades memory for communication.
