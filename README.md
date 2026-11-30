# SFcalculator_torch
![licence](https://img.shields.io/github/license/rs-station/SFcalculator_torch)
![Build](https://github.com/rs-station/SFcalculator_torch/workflows/Build/badge.svg)
[![codecov](https://codecov.io/gh/rs-station/SFcalculator_torch/branch/master/graph/badge.svg)](https://codecov.io/gh/rs-station/SFcalculator_torch)
[![PyPI](https://img.shields.io/pypi/v/SFcalculator-torch?color=blue)](https://pypi.org/project/SFcalculator-torch/)
[![Docs](https://img.shields.io/badge/docs-rs--station.org-violet)](https://rs-station.org/SFcalculator_torch/)
[![BioRXiv](https://img.shields.io/badge/BioRXiv-10.1101%2F2025.01.12.632630v2-b31b1b?)](https://www.biorxiv.org/content/10.1101/2025.01.12.632630v2)


Differentiable structure factors in PyTorch: `SFcalculator` computes
F_model = k_total (F_protein + k_mask F_mask) for an atomic model, including bulk solvent and
scaling, so that X-ray crystallography and cryo-EM data can be used as a loss for
coordinates, B-factors, occupancies or deep generative models of structure.

**Documentation: https://rs-station.org/SFcalculator_torch/** (user guide, tutorials and API reference).

To install this package:

1. Create a python environment with package manager you like ([mambaforge](https://github.com/mamba-org/mamba) recommended).

2. Install [Pytorch](https://pytorch.org/get-started/locally/)

3. Install `SFcalculator-torch`
    ```bash
    pip install SFcalculator-torch
    ```
 
For walkthrough tutorials, see https://rs-station.org/SFcalculator_torch/tutorials/

### Memory-bounded structure factors

By default, `calc_fprotein` builds several atoms-by-reflections tensors at once, which can
run out of memory for large models. The opt-in `"streamed"` and `"compiled"` backends process
reflections in tiles instead, so this working memory scales with atoms × `reflection_chunk_size`.
These backends were contributed by [Joren Retel](https://github.com/jorenretel)
([#38](https://github.com/rs-station/SFcalculator_torch/pull/38)):

```python
from SFC_Torch import SFcalculator

calculator = SFcalculator(
    "model.pdb", dmin=3.0, set_experiment=False, device="cuda:0",
    fprotein_backend="streamed", reflection_chunk_size=8192,
)
fprotein = calculator.calc_fprotein(Return=True)
```

| `fprotein_backend` | Devices | Gradients | Notes |
|---|---|---|---|
| `"dense"` (default) | CPU, CUDA | any order | Original calculation |
| `"streamed"` | CPU, CUDA | any order | Recomputes tiles during backward: less memory, more compute |
| `"compiled"` | CUDA | first order | `"streamed"` with tiles compiled by `torch.compile`; compiles on first use and needs a working CUDA `torch.compile` setup (see below) |

![Peak GPU memory and time of the F_protein backends](https://raw.githubusercontent.com/rs-station/SFcalculator_torch/master/docs/images/backend_scaling.png)

Forward + backward pass (gradients w.r.t. coordinates) on 31 PDB entries with 21 space groups
(P1 to F432), 439 to 34,489 atoms and 3k to 711k reflections, on one H100. The dense backend's
memory grows with N(reflections) × N(atoms) × N(sym ops) until it runs out of memory. The tiled
backends ran every entry, peaking at 24.5 GiB (streamed) and 5.1 GiB (compiled) with
`reflection_chunk_size=8192`, or 6.3 and 3.4 GiB with the default 2048, and give the same
structure factors, gradients and R factors as dense.

Larger tiles use more memory; inputs and outputs still scale with the number of reflections.
Do not modify the inputs before backward has finished. Reading or assigning `fullsf_tensor`
caches the full per-atom table and switches the calculator back to the dense calculation (with
its memory cost), so in-place edits to it keep working; a warning is issued when this happens,
and assigning `fullsf_tensor = None` returns to the tiled backend. `calc_fprotein_batch` always
uses the dense calculation, but does not switch `calc_fprotein` back to it.

**Compile time of `"compiled"`.** The first call compiles the tile kernels, which can take
minutes, and the cost grows with the number of symmetry operators: in our benchmarks on an H100,
roughly 10–60 s for space groups with up to 9 operators and about 500 s for F432 (96 operators).
It recompiles for every new signature, e.g. with vs. without gradients, B factors or
occupancies requiring grad, or a different model or last-tile shape; compiled kernels are cached
only within the process (plus the on-disk Inductor cache). Its speed advantage also shrinks with
many symmetry operators: with 24–48 operators it runs at about the dense speed. Use it for long
refinements where the compilation is amortized, and `"streamed"` for short or one-off calculations.

The `"compiled"` backend needs a working CUDA `torch.compile` setup. On first use, Triton
builds a small C helper and compiles kernels, which requires a C compiler, the CUDA headers
and `ptxas`. PyTorch installed from pip usually comes with a Triton that bundles the headers
and `ptxas`. In a conda environment, install the toolkit for your CUDA version, e.g.
`cuda-nvcc` (which also brings a matching compiler) and `cuda-cudart-dev`. Compile errors
that mention `gcc`, `main.c` or `ptxas` point to this setup; you can check it with:

```sh
python -c "import torch; print(torch.compile(torch.sin)(torch.ones(1, device='cuda')))"
```

### Citing

```
@article{li2025sfcalculator,
  title={SFCalculator: connecting deep generative models and crystallography},
  author={Li, Minhuan and Dalton, Kevin M and Hekstra, Doeke Romke},
  journal={bioRxiv},
  pages={2025--01},
  year={2025},
  publisher={Cold Spring Harbor Laboratory}
}
```

