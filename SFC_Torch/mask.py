import torch

# Largest number of voxels passed to torch.quantile for the solvent mask cutoff.
QUANTILE_SAMPLE_SIZE = 5_000_000


def reciprocal_grid(Hp1_array, Fp1_tensor, gridsize, batchsize=None):
    """
    Construct a reciprocal grid in reciprocal unit cell with HKL array and Structural Factor tensor
    Fully differentiable with torch

    Parameters
    ----------
    Hp1_array: np.int32 array
        The HKL list in the p1 unit cell. Usually the output of expand_to_p1

    Fp1_tensor: torch.complex64 tensor
        Corresponding structural factor tensor. Usually the output of expand_to_p1

    gridsize: array-like, int
        The size of the grid you want to create, the only requirement is "big enough"

    batchsize: int or None, default None
        If given, ``Fp1_tensor`` has shape [batchsize, N_HKL] and a batch of grids is built

    Returns
    -------
    torch.Tensor
        Reciprocal space unit cell grid(s), complex64, shape ``gridsize`` (or
        [batchsize, *gridsize])
    """
    grid = torch.zeros(gridsize, device=Fp1_tensor.device, dtype=torch.complex64)
    tuple_index = tuple(torch.tensor(Hp1_array.T, device=Fp1_tensor.device, dtype=int))  # type: ignore
    if batchsize is not None:
        for i in range(batchsize):
            Fp1_tensor_i = Fp1_tensor[i]
            grid_i = grid.clone()
            grid_i[tuple_index] = Fp1_tensor_i  # Reciprocal Grid of model i
            if i == 0:
                grid_batch = grid_i[None, ...]
            else:
                grid_batch = torch.concat((grid_batch, grid_i[None, ...]), dim=0)  # type: ignore
        return grid_batch  # type: ignore
    else:
        grid[tuple_index] = Fp1_tensor
        return grid

def rsgrid2realmask(rs_grid, solvent_percent=0.50, exponent=50.0, Batch=False):
    """
    Convert reciprocal space grid to real space solvent mask grid, in a
    fully differentiable way with torch

    Parameters
    ----------
    rs_grid: torch.complex64 tensor
        Reciprocal space unit cell grid. Usually the output of reciprocal_grid

    solvent_percent: 0 - 1 float
        The approximate volume percentage of solvent in the system, to generate the cutoff

    exponent: int/float
        The scale used in sigmoid function, to make the distribution binary

    Batch: bool, default False
        ``rs_grid`` is a batch of grids [N_batch, nx, ny, nz]; the cutoff of the first
        grid is used for all

    Returns
    -------
    torch.float32 tensor
    The solvent mask grid in real space, solvent voxels have value close to 1, while protein voxels have value close to 0.
    """
    real_grid = torch.real(torch.fft.fftn(rs_grid, dim=(-3, -2, -1)))
    real_grid_norm = (real_grid - torch.mean(real_grid)) / torch.std(real_grid)
    # With Batch, the cutoff of the first model is used for the whole batch.
    reference = real_grid_norm[0] if Batch else real_grid_norm
    CUTOFF = mask_cutoff(reference, solvent_percent, sample_size=QUANTILE_SAMPLE_SIZE)
    real_grid_mask = torch.sigmoid((CUTOFF - real_grid_norm) * exponent)
    return real_grid_mask


def mask_cutoff(real_grid_norm, solvent_percent, sample_size=QUANTILE_SAMPLE_SIZE):
    """
    Density cutoff of the solvent mask: the `solvent_percent` quantile of the grid values.

    Grids with more than `sample_size` voxels use every k-th voxel (a deterministic, evenly
    spaced subsample), since `torch.quantile` has an input size limit. The cutoff is
    detached from the autograd graph: as a quantile, its gradient flows only through the one
    or two voxels at the quantile, which change discontinuously with the model, so keeping it
    would make gradients of anything downstream of the mask jump between nearly identical
    inputs. The mask still depends differentiably on the model through the voxel values.

    Parameters
    ----------
    real_grid_norm: torch.float32 tensor
        Normalized real space grid

    solvent_percent: 0 - 1 float
        The approximate volume percentage of solvent in the system

    sample_size: int, default 5,000,000
        Maximum number of voxels passed to `torch.quantile`

    Returns
    -------
    0-dim torch.float32 tensor, without gradient
    """
    values = real_grid_norm.detach().flatten()
    if values.numel() > sample_size:
        stride = -(-values.numel() // sample_size)  # ceil division
        values = values[::stride]
    return torch.quantile(values.float(), solvent_percent)


def realmask2Fmask(real_grid_mask, H_array, cell_volume=1.0, batchsize=None):
    """
    Convert real space solvent mask grid to mask structural factor, in a fully differentiable
    manner

    Parameters
    ----------
    real_grid_mask: torch.float32 tensor
        The solvent massk grid in real space unit cell. Usually the output of rsgrid2realmask

    H_array: array-like, int
        The HKL list we are interested in to assign structural factors

    cell_volume: float
        Unit cell volume, used to normalize the FFT so that Fmask is on the same
        absolute (electron) scale as the atomic structure factors Fprotein.
        Fmask(h) = (V/N) * sum_j rho_j * exp(2*pi*i*h.r_j)

    batchsize: int or None, default None
        Set if ``real_grid_mask`` is a batch of grids

    Returns
    -------
    torch.complex64 tensor
    Solvent mask structural factor corresponding to the HKL list in H_array
    """
    Fmask_grid = torch.fft.ifftn(real_grid_mask, dim=(-3, -2, -1)) * cell_volume
    tuple_index = tuple(torch.tensor(H_array.T, device=Fmask_grid.device, dtype=int))  # type: ignore
    if batchsize is not None:
        Fmask = Fmask_grid[(slice(None), *tuple_index)]
    else:
        Fmask = Fmask_grid[tuple_index]
    return Fmask
