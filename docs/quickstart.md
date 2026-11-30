# Quick start

This page computes \(F_\text{model}\) and R factors for a small protein in a few lines. It
runs on a CPU in under a minute.

## Get example data

We use PDB entry 1DUR (a 55-residue ferredoxin, P2₁2₁2₁, 2.0 Å), whose model and
reflection data are part of SFcalculator's test suite:

```python
import urllib.request

base = "https://raw.githubusercontent.com/rs-station/SFcalculator_torch/master/tests/data/"
for name in ["1dur.pdb", "1dur.mtz"]:
    urllib.request.urlretrieve(base + name, name)
```

## Compute F_model and R factors

```python
import numpy as np
import torch
from SFC_Torch import SFcalculator

np.random.seed(0)                           # get_scales_adam subsamples reflections

sfc = SFcalculator(
    "1dur.pdb",                             # atomic model (PDB or mmCIF)
    "1dur.mtz",                             # reflection data (MTZ or SF-CIF)
    expcolumns=["FP", "SIGFP"],             # amplitude and sigma columns
    freeflag="FreeR_flag", testset_value=0, # free set
    device=torch.device("cpu"),             # default: GPU if available
)
sfc.inspect_data()                          # solvent fraction, grid size for the mask
sfc.calc_fprotein()                         # F_protein: atomic model
sfc.calc_fsolvent()                         # F_mask: bulk solvent
sfc.get_scales_adam()                       # k_iso, k_mask, U_aniso per resolution bin
print(f"R_work = {sfc.r_work.item():.4f}, R_free = {sfc.r_free.item():.4f}")
```

```text
R_work = 0.1513, R_free = 0.1420
```

The model structure factors are complex PyTorch tensors, one per reflection of the data:

```python
fmodel = sfc.calc_ftotal()
print(fmodel.shape, fmodel.dtype)
```

```text
torch.Size([3197]) torch.complex64
```

`sfc.summarize()` prints the R factors and scales per resolution bin, and
`sfc.prepare_dataset("HKL_array", "Ftotal_HKL").write_mtz("fmodel.mtz")` writes
\(F_\text{model}\) to an MTZ file.

## Take a gradient

Every step above is differentiable. To get the gradient of a loss with respect to the
atomic coordinates, pass coordinates that require gradients:

```python
xyz = sfc.atom_pos_orth.clone().requires_grad_(True)
sfc.calc_fprotein(atoms_position_tensor=xyz)
sfc.calc_fsolvent()
fmodel = sfc.calc_ftotal()

work = (~sfc.free_flag) & (~sfc.Outlier)
loss = ((sfc.Fo[work] - fmodel.abs()[work]) ** 2).mean()
loss.backward()
print(xyz.grad.shape)
```

```text
torch.Size([488, 3])
```

## Next steps

- [Core concepts](guide/concepts.md): what is computed, and the vocabulary.
- [Structure factors and scaling](guide/structure-factors.md): the full workflow, step by step.
- [Gradients and optimization](guide/gradients.md): optimization loops and what is differentiable.
- [Tutorials](tutorials/index.md): executed notebooks, including refinement and anomalous data.
- [Large models and memory](guide/large-models.md): when the default backend runs out of memory.
