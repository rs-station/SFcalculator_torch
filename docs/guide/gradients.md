# Gradients and optimization

SFcalculator is written in PyTorch so that you can differentiate through it. Anything that
produces atomic coordinates, B-factors or occupancies as tensors (a neural network, a
rigid-body transform, a normal-mode model, an ensemble generator) can be optimized against
the diffraction data with `loss.backward()`.

## A minimal example

```python
import torch
from SFC_Torch import SFcalculator

sfc = SFcalculator("1dur.pdb", "1dur.mtz", expcolumns=["FP", "SIGFP"],
                   device=torch.device("cpu"))
sfc.inspect_data()
sfc.calc_fprotein()
sfc.calc_fsolvent()
sfc.get_scales_adam()                      # scales are frozen afterwards

xyz = sfc.atom_pos_orth.clone().requires_grad_(True)
biso = sfc.atom_b_iso.clone().requires_grad_(True)

sfc.calc_fprotein(atoms_position_tensor=xyz, atoms_biso_tensor=biso)
sfc.calc_fsolvent()
fmodel = sfc.calc_ftotal()

work = (~sfc.free_flag) & (~sfc.Outlier)  # working set, without outliers
loss = ((sfc.Fo[work] - fmodel.abs()[work]) ** 2).sum() / (sfc.Fo[work] ** 2).sum()
loss.backward()
print(xyz.grad.shape, biso.grad.shape)
```

```text
torch.Size([488, 3]) torch.Size([488])
```

`sfc.free_flag` and `sfc.Outlier` are NumPy boolean arrays; they index tensors directly.
Always compute the loss on the **working set** only, and keep R_free as the independent
check.

## Choosing a loss

`get_rfactors(fmodel)` returns R_work as a differentiable tensor, so it can be used as a
loss, but it is non-smooth (an absolute value). Common smoother choices:

| Loss | Expression |
|---|---|
| Least squares on amplitudes | \(\sum_\text{work} (F_o - \lvert F_\text{model}\rvert)^2\), as above |
| Weighted least squares | divide each term by `sfc.SigF[work] ** 2` |
| Correlation | Pearson correlation of \(F_o\) and \(\lvert F_\text{model}\rvert\), per resolution bin |
| Likelihood | Rice / Wilson likelihood of \(E_o\) given \(E_c\) and \(\sigma_A\), using [`calc_Ec`][SFC_Torch.Fmodel.SFcalculator.calc_Ec] and [`get_sigmaA`][SFC_Torch.Fmodel.SFcalculator.get_sigmaA] |

## An optimization loop

The loop recomputes \(F_\text{protein}\), \(F_\text{mask}\) and \(F_\text{model}\) from the
current parameters at every step. Here six rigid-body parameters of the whole model are
refined after displacing it by 0.84 Å (RMSD); the rotation is parameterized by a rotation
vector:

```python
xyz0 = sfc.atom_pos_orth.detach().clone()   # detach: the model may hold a graph
center = xyz0.mean(0)

def rigid(xyz, rotvec, shift):
    zero = torch.zeros((), dtype=xyz.dtype)
    K = torch.stack([torch.stack([zero, -rotvec[2], rotvec[1]]),
                     torch.stack([rotvec[2], zero, -rotvec[0]]),
                     torch.stack([-rotvec[1], rotvec[0], zero])])
    return (xyz - center) @ torch.linalg.matrix_exp(K).T + center + shift

start = rigid(xyz0, torch.tensor([0.03, -0.04, 0.02]), torch.tensor([0.4, -0.3, 0.5]))

rotvec = torch.zeros(3, requires_grad=True)
shift = torch.zeros(3, requires_grad=True)
optimizer = torch.optim.Adam([rotvec, shift], lr=0.02)
sel = work & (sfc.dHKL >= 3.0)            # rigid-body refinement at low resolution

for step in range(100):
    optimizer.zero_grad()
    xyz = rigid(start, rotvec, shift)
    sfc.calc_fprotein(atoms_position_tensor=xyz)
    sfc.calc_fsolvent()
    fmodel = sfc.calc_ftotal()
    loss = ((sfc.Fo[sel] - fmodel.abs()[sel]) ** 2).sum() / (sfc.Fo[sel] ** 2).sum()
    loss.backward()
    optimizer.step()
```

| step | R_work | R_free | RMSD to deposited model (Å) |
|---|---|---|---|
| 0 | 0.477 | 0.480 | 0.835 |
| 15 | 0.236 | 0.228 | 0.245 |
| 30 | 0.161 | 0.151 | 0.066 |
| 90 | 0.152 | 0.142 | 0.019 |

The [refinement tutorial](../tutorials/refinement.ipynb) runs this example and an
atomic-coordinate refinement, and shows why restraints matter.

!!! warning "Refining individual atoms needs restraints"
    SFcalculator provides the data term only. Optimizing every coordinate freely, without
    geometry restraints, overfits: R_work keeps dropping while R_free rises. Add your own
    restraints or priors (bond lengths, a generative model, an elastic network) to the
    loss, and watch R_free.

### Keeping the mask fixed

Recomputing the mask at every step is the most faithful choice, and it is cheap for small
models. To save time, or to remove the mask from the gradient, compute it once and reuse
it. Because [`calc_fprotein`][SFC_Torch.Fmodel.SFcalculator.calc_fprotein] resets the
stored mask to zero, re-assign the saved copy after each call:

```python
fmask = sfc.calc_fsolvent(Return=True).detach()
for step in range(n_steps):
    optimizer.zero_grad()
    sfc.calc_fprotein(atoms_position_tensor=xyz)
    sfc.Fmask_HKL = fmask              # re-use the fixed mask (Fmask_asu without data)
    fmodel = sfc.calc_ftotal()
    ...
```

### Optimizing the scales with the model

The scale fits freeze the scales. To optimize them jointly with the model, unfreeze them
and pass them to the optimizer:

```python
xyz = sfc.atom_pos_orth.detach().clone().requires_grad_(True)
sfc.unfreeze_scales()
params = [xyz] + sfc.kisos + sfc.kmasks + sfc.uanisos
optimizer = torch.optim.Adam(params, lr=1e-3)
```

Alternatively, keep the scales fixed and refit them every few dozen steps with
`sfc.get_scales_adam(initialize=False)`.

## What is differentiable

| Quantity | Differentiable? | Notes |
|---|---|---|
| \(F_\text{protein}\) w.r.t. coordinates, B-factors, U, occupancies | Yes | All backends; `"dense"` and `"streamed"` to any order, `"compiled"` first order only |
| \(F_\text{mask}\) w.r.t. the model | Yes, through the map values | The solvent cutoff (a quantile of the map) is treated as a constant |
| \(F_\text{model}\) w.r.t. scales | Yes | Freeze/unfreeze with `freeze_scales()` / `unfreeze_scales()` |
| R factors from `get_rfactors(ftotal)` | Yes | Non-smooth; without `ftotal` they are detached |
| `inspect_data` (solvent fraction, grid size) | No | Estimated once |
| `get_sigmaA` | No | Uses detached E values |
| Scale fits (`init_scales`, `get_scales_*`) | No | They are optimizations themselves |
| Atomic scattering factors, symmetry, Miller indices | No | Constants |

!!! info "The solvent-mask cutoff is detached (since 0.4.0)"
    The mask threshold is the `solventpct` quantile of the blurred map. A quantile's
    gradient flows through only the one or two voxels at the threshold, which change
    discontinuously with the model, so gradients through the mask could jump between
    nearly identical inputs. Since version 0.4.0 the cutoff is computed without gradient;
    the mask still depends differentiably on the model through all voxel values. On large
    grids the quantile is computed on an evenly spaced subsample of the voxels, so the
    mask is deterministic.

### Second-order gradients

The `"dense"` and `"streamed"` F_protein backends support higher-order derivatives (for
example, for Hessian-vector products or gradient penalties). The `"compiled"` backend
supports only first-order gradients.

## Performance tips

- Use a GPU (`device=torch.device("cuda")`) for anything beyond small models.
- Evaluate without gradients inside `torch.no_grad()` when you only need numbers.
- For large models, use the `"streamed"` or `"compiled"` backend; see
  [Large models and memory](large-models.md).
- For ensembles, compute many models at once with the [batch methods](batch.md).
