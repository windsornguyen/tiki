# Expert Parallelism (EP)

Expert Parallelism distributes Mixture-of-Experts (MoE) experts across ranks. Each rank holds a subset of experts.

## MoE Basics

```python
# Standard MoE layer
class MoE(nn.Module):
    def __init__(self, num_experts, hidden_dim, expert_dim):
        self.router = Router(hidden_dim, num_experts)
        self.experts = nn.ModuleList([
            FFN(hidden_dim, expert_dim) for _ in range(num_experts)
        ])

    def forward(self, x):
        # Router: [B, S, H] → [B, S, num_experts] probabilities
        probs = self.router(x)  # Soft routing
        expert_idx = probs.topk(k=2)  # Top-2 experts per token

        # Route tokens to experts and combine
        output = torch.zeros_like(x)
        for i, expert in enumerate(self.experts):
            mask = (expert_idx == i)
            output[mask] = expert(x[mask])
        return output
```

## Expert Parallelism

With EP, experts are distributed across ranks:

```
Rank 0: experts 0, 1
Rank 1: experts 2, 3
Rank 2: experts 4, 5
Rank 3: experts 6, 7
```

Communication via all-to-all:

```
1. Route: Each rank determines which tokens go to which expert
2. Dispatch: all_to_all sends tokens to their expert's rank
3. Compute: Each rank processes tokens with its local experts
4. Combine: all_to_all returns results to original ranks
```

## Token Routing

```
Before all_to_all (each rank has B*S/EP tokens):
  Rank 0: [tokens for E0, E1, E2, ..., E7]
  Rank 1: [tokens for E0, E1, E2, ..., E7]

After all_to_all (each rank has tokens for its experts):
  Rank 0: [all tokens for E0, E1]
  Rank 1: [all tokens for E2, E3]
```

## EP + TP Constraint

**When combining EP with TP, you MUST enable SP.**

Why: TP changes activation shapes within attention/MLP. Without SP, the activation shapes don't match between TP regions and non-TP regions, breaking the MoE routing.

```python
if flags.ep and flags.tp and not flags.sp:
    raise ValueError("EP + TP requires SP")
```

## Load Balancing

MoE training often adds an auxiliary loss to encourage balanced expert usage:

```python
# Auxiliary loss to balance expert load
expert_counts = (expert_idx == i).sum() for each expert
load_balance_loss = CV(expert_counts)  # Coefficient of variation
total_loss = task_loss + alpha * load_balance_loss
```

## References

- [GShard Paper](https://arxiv.org/abs/2006.16668)
- [Switch Transformer](https://arxiv.org/abs/2101.03961)
- [Megatron-LM MoE](https://github.com/NVIDIA/Megatron-LM)
