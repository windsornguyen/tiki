# Copyright (c) 2025 Dedalus Labs, Inc.
# SPDX-License-Identifier: MIT

"""DeviceMesh abstraction for multi-dimensional parallelism.

DeviceMesh carves ranks into logical axes (dp, tp, pp, etc.) and manages
the corresponding process groups. This is the foundation for composing
multiple parallelism strategies.

Example:
    # 8 GPUs: 2 data-parallel × 2 tensor-parallel × 2 pipeline stages
    config = MeshConfig(dp=2, tp=2, pp=2)
    mesh = create_device_mesh(config)

    dp_group = mesh.get_group("dp")  # For gradient sync
    tp_group = mesh.get_group("tp")  # For tensor parallel collectives
    pp_group = mesh.get_group("pp")  # For pipeline send/recv
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch.distributed as dist


if TYPE_CHECKING:
    from torch.distributed.device_mesh import DeviceMesh


@dataclass
class MeshConfig:
    """Configuration for device mesh dimensions.

    Each dimension represents a parallelism axis. The product of all dimensions
    must equal world_size.

    Attributes:
        dp: Data parallel dimension (FSDP sharding).
        tp: Tensor parallel dimension.
        pp: Pipeline parallel dimension.
        cp: Context parallel dimension.
        ep: Expert parallel dimension.
        sp: Sequence parallel dimension (often == tp).
        vp: Vocabulary parallel dimension (often == tp).
    """

    dp: int = 1
    tp: int = 1
    pp: int = 1
    cp: int = 1
    ep: int = 1
    sp: int = 1
    vp: int = 1

    @property
    def world_size(self) -> int:
        """Total number of ranks required."""
        return self.dp * self.tp * self.pp * self.cp * self.ep

    def validate(self, actual_world_size: int) -> None:
        """Validate mesh config against actual world size.

        Args:
            actual_world_size: The actual number of ranks in the job.

        Raises:
            ValueError: If config doesn't match world size.
        """
        expected = self.world_size
        if expected != actual_world_size:
            msg = f"MeshConfig requires {expected} ranks (dp={self.dp} × tp={self.tp} × pp={self.pp}), but world_size={actual_world_size}"
            raise ValueError(msg)


def create_device_mesh(config: MeshConfig, device_type: str = "cuda") -> DeviceMesh:
    """Create a DeviceMesh from MeshConfig.

    Args:
        config: Mesh dimension configuration.
        device_type: Device type ("cuda", "cpu").

    Returns:
        DeviceMesh with named dimensions.

    Raises:
        ValueError: If config doesn't match world size.
        RuntimeError: If distributed is not initialized.

    Example:
        config = MeshConfig(dp=2, tp=4)
        mesh = create_device_mesh(config)

        # Get process group for tensor parallelism
        tp_pg = mesh.get_group("tp")
    """
    if not dist.is_initialized():
        msg = "torch.distributed must be initialized before creating DeviceMesh"
        raise RuntimeError(msg)

    world_size = dist.get_world_size()
    config.validate(world_size)

    from torch.distributed.device_mesh import init_device_mesh

    # Build mesh shape and dim names (only include dims > 1)
    dims: list[tuple[str, int]] = []
    if config.dp > 1:
        dims.append(("dp", config.dp))
    if config.tp > 1:
        dims.append(("tp", config.tp))
    if config.pp > 1:
        dims.append(("pp", config.pp))
    if config.cp > 1:
        dims.append(("cp", config.cp))
    if config.ep > 1:
        dims.append(("ep", config.ep))

    if not dims:
        # Single-GPU case: create 1D mesh
        dims = [("dp", 1)]

    dim_names = tuple(d[0] for d in dims)
    mesh_shape = tuple(d[1] for d in dims)

    return init_device_mesh(device_type, mesh_shape, mesh_dim_names=dim_names)


def get_mesh_info(mesh: DeviceMesh) -> dict[str, int]:
    """Get info about ranks in each mesh dimension.

    Args:
        mesh: The device mesh.

    Returns:
        Dict mapping dim name to this rank's coordinate in that dim.
    """
    info = {}
    for i, name in enumerate(mesh.mesh_dim_names or []):
        # Get this rank's position in the mesh
        coord = mesh.get_coordinate()
        if coord is not None:
            info[name] = coord[i]
    return info
