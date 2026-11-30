---
hide:
  - navigation
---

# SFcalculator

**Differentiable structure factors in PyTorch, for crystallography and cryo-EM.**

SFcalculator computes the structure factors of an atomic model, including bulk solvent and
scaling, as a chain of PyTorch operations:

\[
F_\text{model}(\mathbf{h}) = k_\text{total}(\mathbf{h})\,\bigl(F_\text{protein}(\mathbf{h}) + k_\text{mask}\,F_\text{mask}(\mathbf{h})\bigr)
\]

Because every step is differentiable, you can back-propagate from a loss on the diffraction
data (an R factor, a likelihood, a correlation) to the atomic coordinates, B-factors and
occupancies, or to whatever produced them, such as a deep generative model of protein
structure. SFcalculator is the bridge between machine-learning models of structure and
X-ray crystallography or cryo-EM data.

[Install](installation.md){ .md-button .md-button--primary }
[Quick start](quickstart.md){ .md-button }
[User guide](guide/index.md){ .md-button }

## Features

- **Complete F_model**: direct-summation \(F_\text{protein}\) over all atoms and symmetry
  operators, with isotropic or anisotropic B-factors and occupancies; a differentiable
  bulk-solvent mask \(F_\text{mask}\); per-resolution-bin scales \(k_\text{iso}\),
  \(k_\text{mask}\) and \(U_\text{aniso}\); R_work/R_free with Wilson outlier rejection.
- **Gradients everywhere**: coordinates, B-factors, occupancies and scales are ordinary
  tensors; use `loss.backward()` and any PyTorch optimizer.
- **Real data in, real data out**: PDB/mmCIF models, MTZ or SF-CIF reflection files
  (via [gemmi](https://gemmi.readthedocs.io) and
  [reciprocalspaceship](https://rs-station.github.io/reciprocalspaceship/)), all 230 space
  groups; export to MTZ and PDB.
- **GPU and large models**: runs on CUDA; memory-bounded `"streamed"` and `"compiled"`
  backends (contributed by [Joren Retel](https://github.com/jorenretel)) handle models
  with tens of thousands of atoms and hundreds of thousands of reflections on a single GPU.
- **Anomalous scattering** (f′, f″ from Cromer-Liberman), **cryo-EM** mode with electron
  scattering factors, and **batched** calculations for ensembles.

## Quick start

```python
from SFC_Torch import SFcalculator

sfc = SFcalculator("1dur.pdb", "1dur.mtz", expcolumns=["FP", "SIGFP"],
                   freeflag="FreeR_flag", testset_value=0)
sfc.inspect_data()        # solvent fraction and grid size for the mask
sfc.calc_fprotein()       # F_protein from the atomic model
sfc.calc_fsolvent()       # F_mask from the bulk-solvent mask
sfc.get_scales_adam()     # fit k_iso, k_mask, U_aniso per resolution bin
sfc.summarize()           # R_work / R_free per resolution bin
```

See the [quick start](quickstart.md) for where to get the example files and what each step
prints, and the [tutorials](tutorials/index.md) for complete, executed notebooks.

## Install

```bash
pip install sfcalculator-torch
```

Install [PyTorch](https://pytorch.org/get-started/locally/) for your hardware first; see
[Installation](installation.md) for details. The package is imported as `SFC_Torch`.

## Citing

If you use SFcalculator in your research, please cite:

> Minhuan Li, Kevin M. Dalton, Doeke R. Hekstra. **SFCalculator: connecting deep generative
> models and crystallography.** *bioRxiv* (2025).
> [doi:10.1101/2025.01.12.632630](https://doi.org/10.1101/2025.01.12.632630)

```bibtex
@article{li2025sfcalculator,
  title     = {SFCalculator: connecting deep generative models and crystallography},
  author    = {Li, Minhuan and Dalton, Kevin M and Hekstra, Doeke Romke},
  journal   = {bioRxiv},
  pages     = {2025--01},
  year      = {2025},
  doi       = {10.1101/2025.01.12.632630},
  publisher = {Cold Spring Harbor Laboratory}
}
```

## Links

- Source code and issues: [github.com/rs-station/SFcalculator_torch](https://github.com/rs-station/SFcalculator_torch)
- Package: [pypi.org/project/SFcalculator-torch](https://pypi.org/project/SFcalculator-torch/)
- Preprint: [bioRxiv 10.1101/2025.01.12.632630](https://www.biorxiv.org/content/10.1101/2025.01.12.632630)
- Related: [reciprocalspaceship](https://rs-station.github.io/reciprocalspaceship/),
  [gemmi](https://gemmi.readthedocs.io), and the other tools of
  [rs-station](https://rs-station.org)

SFcalculator is developed by Minhuan Li in the [Hekstra Lab](https://github.com/Hekstra-Lab)
at Harvard University and released under the MIT License.
