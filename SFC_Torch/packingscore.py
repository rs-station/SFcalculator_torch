import torch
import numpy as np
from .voxel import voxelvalue_torch_p1

# Target number of elements of the largest intermediate tensor when rendering the grid
# (2**28 float32 elements = 1 GiB).
GRID_CHUNK_ELEMENTS = 2**28


def packingscore_voxelgrid_torch(
    atom_pos_orth,
    unit_cell,
    space_group,
    vdw_rad,
    unitcell_grid_center_orth_tensor,
    CUTOFF=0.0001,
    grid_chunk_size=None,
):
    """
    Calculate the grid occupancy and clash percentage as packing score

    Parameters
    ----------
    atom_pos_orth: torch.tensor, [N_atom, 3]
        asu model in cartesian coordinates, better remove all hydrogen atoms at the beginning

    unit_cell: gemmi.UnitCell

    space_group: gemmi.SpaceGroup

    vdw_rad: torch.tensor, [N_atom, ]
        vdw radius of atoms, use vdw_rad_tensor to calculate

    unitcell_grid_center_orth_tensor: torch.float32 tensor, [N_grid, 3]
        center positions of all grids in carteisian space, use unitcell_grid_center to calculate

    CUTOFF: float, default 0.0001, must < 0.5
        cutoff to convert into binary map; Larger cutoff means slower decay further

    grid_chunk_size: int or None, default None
        Number of grid points rendered at once. The rendering builds
        [grid_chunk_size, N_atoms, N_ops, 3] tensors, so this bounds the memory for large
        unit cells and high-symmetry space groups. None picks a size that keeps each such
        tensor below about 1 GiB (float32).

    Returns
    -------
    Percentage of the occupancy of all unitcell grids, and percentage
    of clash grids between all symmetrical pairs.
    """
    N_grid = len(unitcell_grid_center_orth_tensor[:, 0])
    spacing = torch.max(
        unitcell_grid_center_orth_tensor[1] - unitcell_grid_center_orth_tensor[0]
    )
    # s ~ log(1/c -1) / (d/2 - r)
    spacing = torch.maximum(spacing, torch.tensor(3.5))
    steepness = np.log(1.0 / CUTOFF - 1.0) / (spacing / 2.0 - 1.5)

    if grid_chunk_size is None:
        n_ops = sum(1 for _ in space_group.operations())
        per_grid_point = max(1, len(atom_pos_orth) * n_ops * 3)
        grid_chunk_size = max(1, GRID_CHUNK_ELEMENTS // per_grid_point)
    elif grid_chunk_size <= 0:
        raise ValueError("grid_chunk_size must be positive")

    # The scores are counts, so no gradient is needed; render the grid in chunks.
    n_occupied = 0
    n_clash = 0
    with torch.no_grad():
        for start in range(0, N_grid, grid_chunk_size):
            voxel_map_p1 = voxelvalue_torch_p1(
                unitcell_grid_center_orth_tensor[start : start + grid_chunk_size],
                atom_pos_orth,
                unit_cell,
                space_group,
                vdw_rad,
                s=steepness,
                binary=True,
                cutoff=CUTOFF,
            )
            n_occupied += torch.count_nonzero(voxel_map_p1)
            n_clash += torch.count_nonzero(voxel_map_p1 > 1)

    occupancy = n_occupied / N_grid
    clash = n_clash / N_grid

    return occupancy, clash
