"""Input validation of the tiled F_protein backends."""

import numpy as np
import pytest
import torch

from SFC_Torch.compiled import f_protein_compiled
from SFC_Torch.streaming import check_chunk_size


@pytest.mark.parametrize("value", [8, np.int64(8)])
def test_check_chunk_size_accepts_integers(value):
    assert check_chunk_size(value) == 8
    assert type(check_chunk_size(value)) is int


@pytest.mark.parametrize("value,error", [(True, TypeError), (1.5, TypeError), ("8", TypeError),
                                         (0, ValueError), (-3, ValueError)])
def test_check_chunk_size_rejects(value, error):
    with pytest.raises(error):
        check_chunk_size(value)


def _inputs(n_atoms=4, n_hkl=5):
    hkl = torch.ones(n_hkl, 3)
    dr2 = torch.ones(n_hkl)
    scattering = torch.ones(2, n_hkl)
    indices = torch.zeros(n_atoms, dtype=torch.int64)
    rotations = torch.eye(3)[None]
    translations = torch.zeros(1, 3)
    orth2frac = torch.eye(3)
    positions = torch.rand(n_atoms, 3)
    b_iso = torch.ones(n_atoms)
    aniso = torch.zeros(n_atoms, 3, 3)
    occupancy = torch.ones(n_atoms)
    return [hkl, dr2, scattering, indices, rotations, translations, orth2frac,
            positions, b_iso, aniso, occupancy]


def test_compiled_eager_runs():
    out = f_protein_compiled(*_inputs(), chunk_size=2, compile_kernel=False)
    assert out.shape == (5,) and out.dtype == torch.complex64


@pytest.mark.parametrize(
    "index,value,kwargs,error",
    [
        (None, None, {"compile_kernel": 1}, TypeError),
        (0, torch.ones(5, 3, dtype=torch.float64), {}, ValueError),  # hkl dtype
        (0, torch.ones(5, 2), {}, ValueError),  # hkl shape
        (2, torch.ones(2, 4), {}, ValueError),  # scattering shape
        (2, torch.ones(2, 5, dtype=torch.float64), {}, ValueError),  # scattering dtype
        (3, torch.zeros(4, dtype=torch.int32), {}, ValueError),  # index dtype
        (8, torch.ones(4, dtype=torch.float64), {}, ValueError),  # parameter dtype
        (None, None, {"compile_kernel": True}, ValueError),  # CUDA required
    ],
)
def test_compiled_rejects_bad_inputs(index, value, kwargs, error):
    if kwargs.get("compile_kernel") is True and torch.cuda.is_available():
        pytest.skip("CUDA is available, so compile_kernel=True is valid")
    inputs = _inputs()
    if index is not None:
        inputs[index] = value
    kwargs.setdefault("compile_kernel", False)
    with pytest.raises(error):
        f_protein_compiled(*inputs, **kwargs)
