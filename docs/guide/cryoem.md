# Cryo-EM mode

Electrons are scattered by the electrostatic potential rather than the electron density,
so cryo-EM maps call for electron scattering factors. With `mode="cryoem"`, SFcalculator
uses the 5-Gaussian electron form factors of International Tables for Crystallography
Vol. C (2011), table 4.3.2.2, the same parametrization as cctbx and CCP4.

```python
sfc = SFcalculator(model, map_coefficients, expcolumns=["F", "PHI"],
                   set_experiment=False, mode="cryoem")
```

What changes in cryo-EM mode:

- **Scattering factors**: electron instead of X-ray form factors. Anomalous scattering is
  not available.
- **Miller indices**: the HKL list of `mtzdata` is used as it is, without mapping it to a
  reciprocal asymmetric unit (`Hasu_array` equals `HKL_array`). Without `mtzdata`, the
  reciprocal ASU of the model's space group (usually P1) up to `dmin` is used.

Everything else, including gradients, the F_protein backends and the batch methods, works
the same way.

## From a map to structure factors

A cryo-EM map is a real-space grid in a box. Treat the box as a P1 unit cell, Fourier
transform the map with gemmi to get map coefficients, and give them to SFcalculator as a
`reciprocalspaceship` DataSet. The model must be in the same coordinate frame as the map
(as deposited models in the PDB are, for maps with their origin at zero).

```python
import gemmi
import numpy as np
import reciprocalspaceship as rs
import torch
from SFC_Torch import SFcalculator, PDBParser

ccp4 = gemmi.read_ccp4_map("emd_51384.map.gz")      # 140^3 voxels, 127.75 Å box
ccp4.setup(0.0)
coefs = gemmi.transform_map_to_f_phi(ccp4.grid, half_l=True)
asu = coefs.prepare_asu_data(dmin=4.0, with_000=False)

hkl, f = asu.miller_array, asu.value_array
ds = rs.DataSet(
    {"H": hkl[:, 0], "K": hkl[:, 1], "L": hkl[:, 2],
     "F": np.abs(f), "PHI": np.angle(f, deg=True)},
    cell=ccp4.grid.unit_cell, spacegroup=gemmi.SpaceGroup("P 1"),
).set_index(["H", "K", "L"]).infer_mtz_dtypes()

model = PDBParser("9gj8.cif")                        # deposited model, 13,072 atoms
sfc = SFcalculator(model, ds, expcolumns=["F", "PHI"], set_experiment=False,
                   mode="cryoem", fprotein_backend="streamed", device=torch.device("cpu"))
fmodel = sfc.calc_fprotein(Return=True)              # [N_HKL] complex, aligned with ds
```

`expcolumns` must name columns of the DataSet even with `set_experiment=False`: rows with
missing values in them are dropped (the default, `["FP", "SIGFP"]`, raises an error here).
The model file of a cryo-EM entry usually has a dummy unit cell (1 Å, P1); SFcalculator
logs a warning and uses the map's box instead.

The [cryo-EM tutorial](../tutorials/cryoem.ipynb) runs this example end to end.

## Comparing model and map: Fourier shell correlation

The map-model FSC per resolution shell is a natural, differentiable figure of merit:

\[
\text{FSC}(\text{shell}) = \frac{\sum \operatorname{Re}\bigl(F_\text{map}\,F^*_\text{model}\bigr)}
{\sqrt{\sum |F_\text{map}|^2 \sum |F_\text{model}|^2}}
\]

```python
fmap = torch.tensor(ds.to_structurefactor("F", "PHI").to_numpy(), dtype=torch.complex64)
for b in range(sfc.n_bins):
    shell = sfc.bins == b
    num = (fmap[shell] * fmodel[shell].conj()).real.sum()
    den = (fmap[shell].abs().square().sum() * fmodel[shell].abs().square().sum()).sqrt()
    print(sfc.bin_labels[b], f"{(num / den).item():.3f}")
```

```text
127.75 - 35.43 0.801
35.43 - 27.88 0.853
27.88 - 21.87 0.714
21.87 - 17.16 0.807
17.16 - 13.46 0.813
13.46 - 10.56 0.824
10.56 - 8.29 0.858
8.29 - 6.50 0.833
6.50 - 5.10 0.889
5.10 - 4.00 0.936
```

(EMD-51384, sticholisin II in lipid vesicles at 2.1 Å, with model 9GJ8, cut at 4 Å. The
map also contains lipid density that the model doesn't, which lowers the low-resolution
FSC.)

The bulk-solvent mask, the scales and the R factors are designed for crystallographic
data. In cryo-EM refinement, losses are usually built directly on \(F_\text{protein}\) and
the map coefficients, as above, or on a likelihood with \(\sigma_A\) per shell.

## Tips

- Cut the resolution (`dmin` in `prepare_asu_data`) to what you need: the cost grows with
  the cube of the resolution.
- Large boxes and models: use `fprotein_backend="streamed"` or `"compiled"` (see
  [Large models](large-models.md)). The calculation above (13k atoms, 68k reflections)
  takes about 17 s on a CPU with the streamed backend.
- To focus on a region, cut a smaller box from the map around it and shift the model
  accordingly.
