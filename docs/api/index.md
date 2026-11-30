# API reference

The public API, generated from the docstrings. Most users only need two classes:

- [`SFcalculator`](sfcalculator.md): the structure factor calculator.
- [`PDBParser`](pdbparser.md): the model reader and editor.

Both, as well as [`fetch_pdb`][SFC_Torch.io.fetch_pdb] and
[`fetch_pdbredo`][SFC_Torch.io.fetch_pdbredo], can be imported from the top-level package:

```python
from SFC_Torch import SFcalculator, PDBParser, fetch_pdb, fetch_pdbredo
```

The other pages document the lower-level functions that `SFcalculator` is built from. They
are useful if you want to compose your own pipeline, e.g. a custom solvent model or a
Patterson-based loss:

| Module | Content |
|---|---|
| [`SFC_Torch.Fmodel`, `streaming`, `compiled`](backends.md) | The three F_protein implementations |
| [`SFC_Torch.symmetry`](symmetry.md) | Reciprocal ASU, P1 expansion, polar axes |
| [`SFC_Torch.mask`](mask.md) | Differentiable bulk-solvent mask |
| [`SFC_Torch.packingscore`](packingscore.md) | Solvent fraction and clash score on a grid |
| [`SFC_Torch.patterson`](patterson.md) | Differentiable Patterson maps |
| [`SFC_Torch.utils`](utils.md) | R factors, Debye-Waller factors, binning, conversions |

Array shapes are written as `[N_atoms, 3]`, `[N_HKL]` and so on. `N_HKL` is the number of
reflections of the data (`HKL_array`), `N_ASU` the number in the reciprocal asymmetric unit
(`Hasu_array`).
