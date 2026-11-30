"""Solvent mask cutoff, packing score chunking, LBFGS scale guard, and assorted API coverage."""

import numpy as np
import pytest
import torch

import SFC_Torch
import SFC_Torch.mask as mask_module
import SFC_Torch.packingscore as packing_module
from SFC_Torch.Fmodel import SFcalculator
from SFC_Torch.mask import mask_cutoff, rsgrid2realmask
from SFC_Torch.packingscore import packingscore_voxelgrid_torch
from SFC_Torch.utils import unitcell_grid_center, vdw_rad_tensor

CPU = torch.device("cpu")


def _calculator(data_pdb, data_mtz_exp, **kwargs):
    calculator = SFcalculator(
        data_pdb,
        data_mtz_exp,
        expcolumns=["FP", "SIGFP"],
        set_experiment=True,
        freeflag="FreeR_flag",
        testset_value=0,
        device=CPU,
        **kwargs,
    )
    calculator.inspect_data()
    return calculator


@pytest.fixture
def calculator(data_pdb, data_mtz_exp):
    calculator = _calculator(data_pdb, data_mtz_exp)
    calculator.calc_fprotein()
    calculator.calc_fsolvent()
    return calculator


# --------------------------------------------------------------------- solvent mask cutoff


def test_mask_cutoff_matches_quantile_and_is_detached():
    grid = torch.randn(10, 12, 14, requires_grad=True)
    cutoff = mask_cutoff(grid, 0.4)
    assert not cutoff.requires_grad
    torch.testing.assert_close(cutoff, torch.quantile(grid.detach().flatten(), 0.4))


def test_mask_cutoff_subsample_is_deterministic():
    generator = torch.Generator().manual_seed(0)
    grid = torch.randn(64, 64, 64, generator=generator)
    first = mask_cutoff(grid, 0.6, sample_size=10_000)
    second = mask_cutoff(grid, 0.6, sample_size=10_000)
    assert torch.equal(first, second)
    # An evenly spaced subsample of random values gives nearly the full quantile.
    full = torch.quantile(grid.flatten(), 0.6)
    assert abs(float(first - full)) < 0.05


def test_rsgrid2realmask_gradient_skips_cutoff():
    """The mask is differentiable through the voxel values, but not through the cutoff."""
    generator = torch.Generator().manual_seed(1)
    rs_grid = torch.complex(
        torch.randn(8, 8, 8, generator=generator), torch.randn(8, 8, 8, generator=generator)
    ).requires_grad_()
    real_mask = rsgrid2realmask(rs_grid, solvent_percent=0.5, exponent=10.0)
    (grad,) = torch.autograd.grad(real_mask.sum(), rs_grid)
    assert torch.isfinite(torch.view_as_real(grad)).all()

    # Same gradient as a mask built with a constant cutoff.
    real_grid = torch.real(torch.fft.fftn(rs_grid, dim=(-3, -2, -1)))
    norm = (real_grid - real_grid.mean()) / real_grid.std()
    cutoff = torch.quantile(norm.detach().flatten(), 0.5)
    reference = torch.sigmoid((cutoff - norm) * 10.0)
    (expected,) = torch.autograd.grad(reference.sum(), rs_grid)
    torch.testing.assert_close(grad, expected)


def test_rsgrid2realmask_batch_uses_first_model_cutoff():
    generator = torch.Generator().manual_seed(2)
    rs_grid = torch.complex(
        torch.randn(2, 6, 6, 6, generator=generator), torch.randn(2, 6, 6, 6, generator=generator)
    )
    batch = rsgrid2realmask(rs_grid, solvent_percent=0.5, Batch=True)
    assert batch.shape == (2, 6, 6, 6)
    real_grid = torch.real(torch.fft.fftn(rs_grid, dim=(-3, -2, -1)))
    norm = (real_grid - real_grid.mean()) / real_grid.std()
    cutoff = torch.quantile(norm[0].flatten(), 0.5)
    torch.testing.assert_close(batch, torch.sigmoid((cutoff - norm) * 50.0))


def test_calc_fsolvent_is_deterministic_with_subsampling(calculator, monkeypatch):
    """Grids larger than the quantile sample size used a random subsample before."""
    monkeypatch.setattr(mask_module, "QUANTILE_SAMPLE_SIZE", 1000)
    first = calculator.calc_fsolvent(Return=True).clone()
    second = calculator.calc_fsolvent(Return=True).clone()
    assert torch.equal(first, second)


def test_calc_fsolvent_gradient_is_finite(calculator):
    positions = calculator.atom_pos_orth.detach().clone().requires_grad_()
    calculator.atom_pos_orth = positions
    calculator.calc_fprotein()
    fsolvent = calculator.calc_fsolvent(Return=True)
    (grad,) = torch.autograd.grad(fsolvent.abs().sum(), positions)
    assert torch.isfinite(grad).all()


# --------------------------------------------------------------------- packing score


def _packing_inputs(calculator):
    vdw = vdw_rad_tensor(calculator.atom_name, device=CPU)
    grid = unitcell_grid_center(calculator.unit_cell, spacing=4.5, return_tensor=True, device=CPU)
    return calculator.atom_pos_orth, calculator.unit_cell, calculator.space_group, vdw, grid


@pytest.mark.parametrize("grid_chunk_size", [1, 37, 10**9])
def test_packingscore_chunks_match_default(data_pdb, grid_chunk_size):
    calculator = SFcalculator(data_pdb, dmin=3.0, set_experiment=False, device=CPU)
    inputs = _packing_inputs(calculator)
    occupancy, clash = packingscore_voxelgrid_torch(*inputs)
    chunked = packingscore_voxelgrid_torch(*inputs, grid_chunk_size=grid_chunk_size)
    assert 0.0 < float(occupancy) < 1.0
    torch.testing.assert_close(chunked[0], occupancy)
    torch.testing.assert_close(chunked[1], clash)


def test_packingscore_rejects_bad_chunk_size(data_pdb):
    calculator = SFcalculator(data_pdb, dmin=3.0, set_experiment=False, device=CPU)
    with pytest.raises(ValueError):
        packingscore_voxelgrid_torch(*_packing_inputs(calculator), grid_chunk_size=0)


def test_inspect_data_with_small_memory_budget(data_pdb, monkeypatch):
    """A tiny chunk budget (as for a huge high-symmetry cell) gives the same result."""
    reference = SFcalculator(data_pdb, dmin=3.0, set_experiment=False, device=CPU)
    reference.inspect_data(verbose=True)
    monkeypatch.setattr(packing_module, "GRID_CHUNK_ELEMENTS", 2**12)
    calculator = SFcalculator(data_pdb, dmin=3.0, set_experiment=False, device=CPU)
    calculator.inspect_data()
    torch.testing.assert_close(calculator.solventpct, reference.solventpct)
    assert calculator.gridsize == reference.gridsize


# --------------------------------------------------------------------- LBFGS scales


def test_get_scales_lbfgs_gives_finite_rfactors(calculator):
    calculator.init_scales(requires_grad=True)
    r_free_init = float(calculator.r_free)
    calculator.get_scales_lbfgs(ls_steps=2, r_steps=2)
    assert np.isfinite(float(calculator.r_work)) and np.isfinite(float(calculator.r_free))
    assert float(calculator.r_free) < r_free_init + 0.01
    assert not any(s.requires_grad for s in calculator.kisos + calculator.kmasks)


@pytest.mark.parametrize("which", ["LS", "r"])
def test_lbfgs_divergence_restores_scales(calculator, which, monkeypatch):
    """If a step makes the scales non-finite, they are restored and the optimization stops."""
    calculator.init_scales(requires_grad=True)
    before = [s.detach().clone() for s in calculator.kmasks + calculator.kisos + calculator.uanisos]
    r_work_before = float(calculator.r_work)

    original = calculator.calc_ftotal

    def poisoned(*args, **kwargs):
        ftotal = original(*args, **kwargs)
        if kwargs.get("scale_mode"):  # Only inside the LBFGS closure.
            return ftotal * float("nan")
        return ftotal

    monkeypatch.setattr(calculator, "calc_ftotal", poisoned)
    run = calculator._get_scales_lbfgs_LS if which == "LS" else calculator._get_scales_lbfgs_r
    loss_track = run(n_steps=3, verbose=False, initialize=False, return_loss=True)

    assert loss_track == []
    after = calculator.kmasks + calculator.kisos + calculator.uanisos
    for old, new in zip(before, after):
        torch.testing.assert_close(new.detach(), old)
    assert float(calculator.r_work) == pytest.approx(r_work_before, abs=1e-6)
    assert np.isfinite(float(calculator.r_free))


def test_lbfgs_rejects_step_that_increases_objective(calculator):
    """A step that makes the objective worse (LBFGS jumping away) is undone."""
    calculator.init_scales(requires_grad=True)
    params = calculator.kmasks + calculator.kisos + calculator.uanisos
    before = [p.detach().clone() for p in params]
    calls = [0]

    def objective():
        # Grows with every evaluation, so the value after the step is always larger.
        calls[0] += 1
        return (sum((p**2).sum() for p in calculator.kisos) + 1.0) * 10.0 ** calls[0]

    loss_track = calculator._run_scale_lbfgs(objective, n_steps=3, lr=0.1, verbose=False)
    assert loss_track == []
    for old, new in zip(before, calculator.kmasks + calculator.kisos + calculator.uanisos):
        torch.testing.assert_close(new.detach(), old)


def test_lbfgs_accepts_decreasing_steps(calculator):
    calculator.init_scales(requires_grad=True)
    loss_track = calculator._get_scales_lbfgs_LS(
        n_steps=3, verbose=True, initialize=False, return_loss=True
    )
    assert len(loss_track) >= 1
    losses = [float(row[0]) for row in loss_track]
    assert all(b <= a for a, b in zip(losses, losses[1:]))


def test_lbfgs_zero_steps_sets_rfactors(calculator):
    calculator.init_scales(requires_grad=True)
    loss_track = calculator._get_scales_lbfgs_LS(
        n_steps=0, verbose=False, initialize=False, return_loss=True
    )
    assert loss_track == []
    assert np.isfinite(float(calculator.r_work))


def test_get_scales_adam_and_summaries(calculator, capsys):
    calculator.get_scales_adam(lr=0.01, n_steps=5, sub_ratio=0.5, initialize=True, verbose=False)
    ftotal = calculator.calc_ftotal()
    calculator.summarize()
    out = capsys.readouterr().out
    assert "r_work" in out and "r_free" in out
    ec = calculator.calc_Ec(ftotal)
    assert ec.shape == ftotal.shape
    for subset in ["working", "all"]:
        sigma_a = calculator.get_sigmaA(ec, subset=subset)
        assert sigma_a.shape == (calculator.n_bins,)
        assert torch.all((sigma_a > 0) & (sigma_a < 1))


# --------------------------------------------------------------------- misc API


def test_coordinate_helpers(data_pdb):
    calculator = SFcalculator(data_pdb, dmin=3.0, set_experiment=False, device=CPU)
    frac = calculator.atom_pos_frac
    torch.testing.assert_close(calculator.frac2orth(frac), calculator.atom_pos_orth, atol=1e-4, rtol=1e-5)
    torch.testing.assert_close(calculator.orth2frac(calculator.atom_pos_orth), frac)
    sym = calculator.exp_sym()
    assert sym.shape == (calculator.n_atoms, calculator.R_G_tensor_stack.shape[0], 3)
    torch.testing.assert_close(sym, calculator.exp_sym(frac))
    assert len(calculator.cra_name) == calculator.n_atoms
    assert set(calculator.unique_atom) == set(calculator.atom_name)


def test_invalid_fprotein_backend(data_pdb):
    with pytest.raises(ValueError):
        SFcalculator(data_pdb, dmin=3.0, set_experiment=False, device=CPU, fprotein_backend="fast")
    with pytest.raises(TypeError):
        SFcalculator(data_pdb, dmin=3.0, set_experiment=False, device=CPU, reflection_chunk_size=1.5)


def test_lazy_imports():
    assert SFC_Torch.SFcalculator is SFcalculator
    assert SFC_Torch.utils.r_factor is not None
    assert callable(SFC_Torch.PDBParser)
    assert "SFcalculator" in dir(SFC_Torch)
    with pytest.raises(AttributeError):
        SFC_Torch.does_not_exist
