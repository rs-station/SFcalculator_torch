# Structure factors and scaling

This page walks through the standard sequence of calls, from a model and data to
\(F_\text{model}\) and R factors. The outputs shown are from 1DUR on a CPU (see
[Loading models and data](loading.md) for the files).

```python
import numpy as np
import torch
from SFC_Torch import SFcalculator

np.random.seed(0)   # get_scales_adam uses random subsets of reflections
sfc = SFcalculator("1dur.pdb", "1dur.mtz", expcolumns=["FP", "SIGFP"],
                   device=torch.device("cpu"))
```

## 1. Inspect the data

```python
sfc.inspect_data(verbose=True)
```

```text
Solvent Percentage: tensor(0.1667)
Grid size: [48, 60, 60]
```

[`inspect_data`][SFC_Torch.Fmodel.SFcalculator.inspect_data] estimates two inputs of the
solvent mask and stores them as `sfc.solventpct` and `sfc.gridsize`:

- the **solvent fraction**: the fraction of a coarse grid over the unit cell (4.5 Å spacing)
  that is not covered by the van der Waals spheres of the atoms and their symmetry mates;
- the **grid size** of the mask: an FFT-friendly grid that samples the data at three times
  its resolution.

Run it once after construction. It is not differentiable and does not need to be repeated
when the coordinates change slightly.

## 2. F_protein

```python
fprotein = sfc.calc_fprotein(Return=True)
print(fprotein.shape, fprotein.dtype, sfc.Fprotein_asu.shape)
```

```text
torch.Size([3197]) torch.complex64 torch.Size([3255])
```

[`calc_fprotein`][SFC_Torch.Fmodel.SFcalculator.calc_fprotein] computes the structure factor
of the atomic model for every reflection of the reciprocal ASU (`Fprotein_asu`) and picks
out the data reflections (`Fprotein_HKL`, aligned with `sfc.Fo`). With `Return=True` it
also returns the result (`Fprotein_HKL` with data, `Fprotein_asu` without).

You can pass new model parameters, which replace the stored ones:

```python
sfc.calc_fprotein(
    atoms_position_tensor=new_xyz,     # [N_atoms, 3], Å
    atoms_biso_tensor=new_b,           # [N_atoms]
    atoms_aniso_uw_tensor=new_u,       # [N_atoms, 3, 3]
    atoms_occ_tensor=new_occ,          # [N_atoms]
)
```

!!! warning "calc_fprotein resets F_mask"
    `calc_fprotein` sets the stored `Fmask_HKL` (or `Fmask_asu`) to zero, so that a stale
    mask is never combined with a new model. Call `calc_fsolvent` after it, or re-assign a
    mask you saved before (see [Gradients](gradients.md#keeping-the-mask-fixed)).

## 3. F_mask

```python
fmask = sfc.calc_fsolvent(Return=True)
```

[`calc_fsolvent`][SFC_Torch.Fmodel.SFcalculator.calc_fsolvent] builds the bulk-solvent
mask from the current \(F_\text{protein}\) and returns its structure factor (see
[Core concepts](concepts.md#f_mask-the-bulk-solvent-mask)). Its parameters:

| Parameter | Default | Meaning |
|---|---|---|
| `solventpct` | from `inspect_data` | Solvent volume fraction (0–1) |
| `gridsize` | from `inspect_data` | Real-space grid [nx, ny, nz] |
| `dmin_mask` | 5.0 | Only F_protein terms with d ≥ `dmin_mask` Å build the mask |
| `dmin_nonzero` | 3.0 | F_mask is set to zero for d ≤ `dmin_nonzero` Å |
| `exponent` | 10.0 | Steepness of the sigmoid that makes the mask binary |

The R factors are not very sensitive to these values; the defaults work for most
crystals.

## 4. Scales

The scales \(k_\text{iso}\), \(k_\text{mask}\) and \(U_\text{aniso}\) are fitted per
resolution bin against the working set, without outliers. There are three ways to set them:

```python
sfc.init_scales(requires_grad=False)       # analytical initial values
print(f"init: R_work = {sfc.r_work.item():.4f}, R_free = {sfc.r_free.item():.4f}")

sfc.get_scales_adam(lr=0.01, n_steps=100, sub_ratio=0.7)   # Adam, bin by bin
print(f"adam: R_work = {sfc.r_work.item():.4f}, R_free = {sfc.r_free.item():.4f}")
```

```text
init: R_work = 0.1586, R_free = 0.1456
adam: R_work = 0.1513, R_free = 0.1420
```

[`init_scales`][SFC_Torch.Fmodel.SFcalculator.init_scales]
:   Solves for \(k_\text{mask}\) and \(k_\text{iso}\) per bin (root finding of a cubic) and
    for \(U_\text{aniso}\) by linear least squares, following Afonine et al. (2013). Fast,
    and a good starting point, but not optimal: always follow it with one of the two fits
    below.

[`get_scales_adam`][SFC_Torch.Fmodel.SFcalculator.get_scales_adam]
:   Starts from `init_scales` (unless `initialize=False`) and runs `n_steps` Adam steps per
    resolution bin on the least-squares loss \(\sum (F_o - |F_\text{model}|)^2\), each on a
    random fraction `sub_ratio` of the bin's reflections. Robust; seed NumPy
    (`np.random.seed`) for reproducible results.

[`get_scales_lbfgs`][SFC_Torch.Fmodel.SFcalculator.get_scales_lbfgs]
:   Starts from `init_scales` and runs `ls_steps` LBFGS steps on the least-squares loss,
    then `r_steps` on R_work. Faster, often slightly better, but LBFGS can be unstable on
    these parameters: if a step makes the scales non-finite or increases the loss, the
    scales of the previous step are restored and a warning is logged.

All three store the scales in `sfc.kisos`, `sfc.kmasks` and `sfc.uanisos` (lists with one
tensor per bin) and update `sfc.r_work` and `sfc.r_free`. The two fits **freeze** the
scales at the end (`requires_grad=False`), so later gradients only flow to the model;
call `sfc.unfreeze_scales()` to optimize them together with the model.

!!! note "When to refit the scales"
    The scales depend on the model. In an optimization loop, either keep them fixed (fine
    for small model changes) or refit them every few dozen steps with
    `get_scales_adam(initialize=False)` or `get_scales_lbfgs()`.

## 5. F_model and R factors

```python
ftotal = sfc.calc_ftotal()            # complex64 [N_HKL], also stored as sfc.Ftotal_HKL
r_work, r_free = sfc.get_rfactors(ftotal)
```

[`calc_ftotal`][SFC_Torch.Fmodel.SFcalculator.calc_ftotal] combines the stored
`Fprotein_HKL` and `Fmask_HKL` with the scales. [`get_rfactors`][SFC_Torch.Fmodel.SFcalculator.get_rfactors]
returns R_work and R_free as tensors, excluding outliers; with `ftotal` it keeps the
autograd graph, without it it uses a detached copy of `sfc.Ftotal_HKL`. Use `mask` to
restrict the reflections, for example to low resolution:

```python
lowres = sfc.dHKL > 4.0
print(sfc.get_rfactors(ftotal, mask=lowres))
```

```text
(tensor(0.1483), tensor(0.1202))
```

[`summarize`][SFC_Torch.Fmodel.SFcalculator.summarize] prints a table per resolution bin,
like `phenix.model_vs_data`:

```python
sfc.summarize()
```

```text
Resolution       N_work  N_free  <Fobs> <|Fmodel|>  R_work  R_free  k_mask   k_iso
27.25 - 6.88         95       5   267.6     246.9   0.241   0.230   0.514   0.808
6.88 - 5.29         100      10   216.3     212.7   0.114   0.157   0.067   0.898
5.29 - 4.69          74      12   225.8     225.3   0.115   0.080   0.019   0.966
4.69 - 4.16         100       9   223.3     223.6   0.121   0.042  -0.027   0.987
4.16 - 3.68         149      18   194.6     190.6   0.129   0.141  -0.016   0.971
3.68 - 3.27         217      14   176.8     178.3   0.132   0.153   0.050   0.988
3.27 - 2.89         307      20   147.2     147.6   0.149   0.127   0.086   1.043
2.89 - 2.56         423      41   126.7     125.6   0.149   0.148   0.000   0.997
2.56 - 2.27         618      56   115.0     112.9   0.156   0.154   0.000   1.025
2.27 - 2.01         843      86   102.3     100.5   0.167   0.165   0.000   0.982
r_work: 0.152
r_free: 0.143
Number of outliers: 0
```

The scales fall off as expected: \(k_\text{mask}\) is large only in the lowest-resolution
bin, where the solvent contributes most, and zero beyond `dmin_nonzero` = 3 Å.

## 6. Normalized amplitudes and sigmaA

For likelihood-based losses you often need normalized structure factors \(E\) and
\(\sigma_A\):

```python
ec = sfc.calc_Ec()             # E values of sfc.Ftotal_HKL, same shape
sigmaA = sfc.get_sigmaA(ec)    # one value per resolution bin
```

[`calc_Ec`][SFC_Torch.Fmodel.SFcalculator.calc_Ec] normalizes \(|F|^2\) by its mean per
resolution bin (with epsilon factors); the observed counterpart is `sfc.Eo`.
[`get_sigmaA`][SFC_Torch.Fmodel.SFcalculator.get_sigmaA] estimates \(\sigma_A\) per bin
from the correlation between \(|E_o|^2\) and \(|E_c|^2\). Both accept batches
([N_batch, N_HKL]).

## 7. Export

[`prepare_dataset`][SFC_Torch.Fmodel.SFcalculator.prepare_dataset] turns any structure
factor attribute into a `reciprocalspaceship` DataSet with amplitude and phase columns,
which you can write as MTZ:

```python
ds = sfc.prepare_dataset("HKL_array", "Ftotal_HKL")
print(ds.head())
ds.write_mtz("1dur_fmodel.mtz")
```

```text
            FMODEL   PHIFMODEL
H K L
0 0 2   328.483063    0.000018
    4   108.365746    0.000077
    6   797.528381    0.000002
    8    65.896034    0.000074
    10  342.850525 -179.999985
```

Use `("Hasu_array", "Fprotein_asu")` for the complete ASU, or `("HKL_array",
"Fprotein_HKL")` for the protein part only. To save the model itself, use
[`savePDB`](io.md#saving-models).
