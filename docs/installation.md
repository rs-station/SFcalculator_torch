# Installation

SFcalculator is a pure-Python package on top of PyTorch. It is published on PyPI as
`sfcalculator-torch` and imported as `SFC_Torch`.

## Requirements

| Requirement | Version |
|---|---|
| Python | 3.10 or newer (tested with 3.10, 3.11, 3.12) |
| [PyTorch](https://pytorch.org) | any recent release (CPU or CUDA) |
| [gemmi](https://gemmi.readthedocs.io) | 0.5.6 – 0.6.7 (installed automatically) |
| [reciprocalspaceship](https://rs-station.github.io/reciprocalspaceship/) | 0.9.18 – 1.0.3 (installed automatically) |
| NumPy | 1.22 or newer, NumPy 2 supported |

`gemmi` is pinned to versions up to 0.6.7 because later releases changed parts of the API
that SFcalculator uses. If another package in your environment needs a newer gemmi, install
SFcalculator in its own environment.

## Steps

1. Create an environment with the package manager you like, for example with
   [miniforge](https://github.com/conda-forge/miniforge):

    ```bash
    mamba create -n sfc python=3.11
    mamba activate sfc
    ```

2. Install PyTorch for your hardware, following the selector on
   [pytorch.org](https://pytorch.org/get-started/locally/). For example:

    === "CUDA (Linux)"

        ```bash
        pip install torch --index-url https://download.pytorch.org/whl/cu126
        ```

    === "CPU only"

        ```bash
        pip install torch --index-url https://download.pytorch.org/whl/cpu
        ```

    === "macOS"

        ```bash
        pip install torch
        ```

3. Install SFcalculator:

    ```bash
    pip install sfcalculator-torch
    ```

4. Check the installation:

    ```bash
    python -c "import SFC_Torch, torch; print(SFC_Torch.__version__, torch.cuda.is_available())"
    ```

## Devices

`SFcalculator` puts all its tensors on one device, given by the `device` argument. The
default is the first GPU if PyTorch can see one, otherwise the CPU:

```python
import torch
from SFC_Torch import SFcalculator

sfc = SFcalculator("model.pdb", "data.mtz", device=torch.device("cpu"))
```

Small models (a few thousand atoms, tens of thousands of reflections) run fine on a CPU.
For larger models, and for optimization loops, a GPU is much faster.

## Optional: toolchain for the `"compiled"` backend

The `"compiled"` [F_protein backend](guide/large-models.md) compiles its kernels with
`torch.compile` on CUDA. On first use, Triton builds a small C helper and compiles kernels,
which needs a C compiler, the CUDA headers and `ptxas`:

- PyTorch installed with pip usually comes with a Triton that bundles the CUDA headers and
  `ptxas`; you only need a system C compiler (`gcc`).
- In a conda environment, install the CUDA toolkit pieces for your CUDA version, for example
  `mamba install -c conda-forge cuda-nvcc cuda-cudart-dev` (`cuda-nvcc` also brings a
  matching compiler).

Check that `torch.compile` works on your GPU with:

```bash
python -c "import torch; print(torch.compile(torch.sin)(torch.ones(1, device='cuda')))"
```

Errors that mention `gcc`, `main.c` or `ptxas` point to this setup. The `"dense"` and
`"streamed"` backends need none of it.

## Development install

```bash
git clone https://github.com/rs-station/SFcalculator_torch.git
cd SFcalculator_torch
pip install -e ".[test]"
pytest
```

To build this documentation locally:

```bash
pip install -e ".[docs]"
mkdocs serve        # live preview at http://127.0.0.1:8000
mkdocs build --strict
```
