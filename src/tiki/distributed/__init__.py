# Copyright (c) 2025 Dedalus Labs, Inc.
# SPDX-License-Identifier: MIT

"""Distributed training primitives.

This module provides Feature implementations for various parallelism strategies:

- **mesh**: DeviceMesh abstraction for multi-dimensional process groups
- **dp**: Data Parallelism via FSDP2
- **tp**: Tensor Parallelism (row/column sharding)
- **sp**: Sequence Parallelism (activation sharding along seq dim)
- **pp**: Pipeline Parallelism (layer sharding + microbatching)
- **cp**: Context Parallelism (full activation sharding along seq)
- **ep**: Expert Parallelism (MoE routing + expert sharding)
- **vp**: Vocabulary Parallelism (embedding/head sharding)

Usage:
    from tiki.distributed import MeshConfig, create_device_mesh
    from tiki.distributed.dp import FSDPFeature
    from tiki.distributed.tp import TPFeature
"""

from tiki.distributed.mesh import MeshConfig, create_device_mesh

__all__ = ["MeshConfig", "create_device_mesh"]
