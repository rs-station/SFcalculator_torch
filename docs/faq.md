# FAQ and troubleshooting

## Installation

??? question "pip wants to upgrade or downgrade gemmi"
    SFcalculator requires `gemmi <= 0.6.7`, because later gemmi releases changed parts of
    the API it uses. If another package needs a newer gemmi, install SFcalculator in its
    own environment.

??? question "`import SFC_Torch` fails, but `pip install sfcalculator-torch` worked"
    The distribution is called `sfcalculator-torch`, the import name is `SFC_Torch`. Also
    check that the Python you run is the one you installed into
    (`python -m pip show sfcalculator-torch`), and that PyTorch is installed: it is not
    pulled in automatically, so you can choose the CPU or CUDA build.

## Data

??? question "`ValueError: [...] columns not included in the mtz file!`"
    The `expcolumns` names don't match your file. List the columns with
    `rs.read_mtz(path).columns` (or `rs.read_cif(path).columns` for SF-CIF) and pass the
    amplitude and sigma columns, e.g. `expcolumns=["F-obs", "SIGF-obs"]`.

??? question "`Experimental data ... should be Structure Factor Amplitude, not Intensity!`"
    SFcalculator needs amplitudes. Convert intensities with French-Wilson, for example
    `reciprocalspaceship.algorithms.scale_merged_intensities(ds, "I", "SIGI")`, and pass the
    resulting `FW-F`/`FW-SIGF` columns. For anomalous data, stack the Friedel mates first
    (`ds.stack_anomalous()`); see [Anomalous scattering](guide/anomalous.md).

??? question "R_free is `nan`"
    There is no test set: either the free-flag column is missing (a warning "No Free Flag
    Column" is logged), or no reflection has `testset_value` in it. Check the flag values
    with `ds[freeflag].value_counts()` and set `freeflag` and `testset_value` accordingly
    (CCP4: `FreeR_flag`, test set 0; PHENIX: `R-free-flags`, test set 1; PDB-REDO: `FREE`,
    test set 0). Some deposited SF-CIF files mark no free set at all; then R_free is
    undefined, and all reflections are in the working set.

??? question "Warning: unit cell or space group from the MTZ does not match the PDB"
    The data's cell and space group are used. Small cell differences are common and
    harmless. A different space group usually means the model and data don't belong
    together, or the data were processed in a different setting.

??? question "Many reflections are flagged as outliers"
    `sfc.Outlier` contains Wilson outliers (improbably strong normalized amplitudes) and
    non-positive amplitudes, which are excluded from the scales and R factors. A large
    number usually indicates a problem with the data (ice rings, wrong columns, twinning).

## Results

??? question "My R factors are higher than those from PHENIX or REFMAC"
    Expected, by about 0.02 in R_free for typical models, mostly because of the simpler
    bulk-solvent model and missing riding hydrogens; models refined with TLS also need
    their total B-factors. See [Validation](guide/validation.md#r-factors-compared-with-refinement-programs).

??? question "`get_scales_lbfgs` logs 'LBFGS scale optimization diverged'"
    An LBFGS step made the scales worse or non-finite, so the scales from before that step
    were restored and the fit stopped. The result is still usable. For a smoother fit, use
    `get_scales_adam`, or call `get_scales_lbfgs` with smaller `ls_lr`/`r_lr`.

??? question "Results change slightly between runs"
    `get_scales_adam` uses random subsets of reflections: seed NumPy with
    `np.random.seed(...)` before calling it. GPU reductions are not bit-for-bit
    deterministic either, which can change LBFGS scale fits in the last digits.

??? question "My gradient is `None` or zero"
    Make sure the tensor you optimize has `requires_grad=True` *and* is passed to
    `calc_fprotein` (or assigned, e.g. `sfc.atom_pos_orth = xyz`) before computing
    F_model. Use `get_rfactors(ftotal)` with the tensor, not `get_rfactors()`, which uses a
    detached copy. Gradients with respect to `atom_b_iso` are zero for atoms with
    anisotropic U, which use `atom_aniso_uw` instead.

## Memory and performance

??? question "CUDA out of memory in `calc_fprotein` / `F_protein`"
    The dense calculation needs memory proportional to N(atoms) × N(reflections). Switch to
    a tiled backend:
    ```python
    sfc = SFcalculator(..., fprotein_backend="streamed", reflection_chunk_size=2048)
    ```
    or `"compiled"` on a GPU. If you set them and still run out of memory, check for the
    `fullsf_tensor` warning: reading `sfc.fullsf_tensor` switches back to the dense
    calculation. See [Large models and memory](guide/large-models.md).

??? question "Out of memory in `calc_fprotein_batch`"
    Lower `PARTITION`, the number of models computed at once. The batch methods always
    use the dense calculation.

??? question "The `compiled` backend fails with errors about `gcc`, `main.c` or `ptxas`"
    `torch.compile` needs a C compiler, the CUDA headers and `ptxas`. With conda, install
    `cuda-nvcc` and `cuda-cudart-dev` for your CUDA version; check with
    `python -c "import torch; print(torch.compile(torch.sin)(torch.ones(1, device='cuda')))"`.
    See [Installation](installation.md#optional-toolchain-for-the-compiled-backend).
    The `"streamed"` backend needs no compiler.

??? question "The first call with `compiled` takes minutes"
    That is the compilation; later calls with the same signature are fast. Each new
    signature (with/without gradients, different model size) compiles again. For short
    calculations use `"streamed"`.

??? question "Can I compute second-order gradients with `compiled`?"
    No, it supports first-order gradients only. Use `"dense"` or `"streamed"` for
    higher-order derivatives.

??? question "`inspect_data` is slow or runs out of memory"
    It renders a grid over the whole unit cell with all symmetry mates. It works in chunks,
    but is still costly for very large cells. You can skip it and pass the solvent fraction
    and grid size directly: `sfc.calc_fsolvent(solventpct=0.5, gridsize=[nx, ny, nz])`.
