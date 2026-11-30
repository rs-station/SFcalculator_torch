# Large models and memory

\(F_\text{protein}\) is computed by direct summation, so its cost grows with
N(reflections) × N(atoms) × N(symmetry operators). The original (`"dense"`) calculation
builds several atoms-by-reflections tensors at once and keeps them for the backward pass,
which can exhaust GPU memory for large models. Two opt-in backends process the reflections
in tiles instead, so their working memory scales with N(atoms) × `reflection_chunk_size`.

!!! tip "Contributed by Joren Retel"
    The `"streamed"` and `"compiled"` backends were designed, implemented and benchmarked by
    [Joren Retel](https://github.com/jorenretel) in
    [#38](https://github.com/rs-station/SFcalculator_torch/pull/38), after running out of GPU
    memory in cryo-EM refinement with [ROCKET](https://github.com/rs-station/ROCKET).
    Thank you, Joren!

## Choosing a backend

```python
import torch
from SFC_Torch import SFcalculator

sfc = SFcalculator(
    "model.pdb", "data.mtz",
    device=torch.device("cuda:0"),
    fprotein_backend="streamed",      # "dense" (default), "streamed" or "compiled"
    reflection_chunk_size=8192,       # reflections per tile (default 2048)
)
fprotein = sfc.calc_fprotein(Return=True)
```

| `fprotein_backend` | Devices | Gradients | When to use |
|---|---|---|---|
| `"dense"` (default) | CPU, CUDA | any order | Small and medium models; the original calculation |
| `"streamed"` | CPU, CUDA | any order | Models that don't fit with `"dense"`; short or one-off calculations |
| `"compiled"` | CUDA only | first order | Long optimizations of large models on a GPU, where the compile time is amortized |

All three give the same structure factors, gradients and R factors to float32 precision
(see [Validation](validation.md)). You can change `sfc.fprotein_backend` and
`sfc.reflection_chunk_size` on an existing calculator.

- **`"streamed"`** runs the dense calculation on one tile of reflections at a time. During
  backward, each tile is recomputed from the inputs (gradient checkpointing) instead of
  storing its intermediates: less memory, more compute.
- **`"compiled"`** does the same with tile kernels compiled by `torch.compile`, written in
  real arithmetic so that the whole tile fuses into a few GPU kernels. It is usually the
  fastest *and* the smallest backend, but it compiles on first use and supports only
  first-order gradients.

!!! tip "Tile size"
    Larger tiles use more memory but run faster. In our benchmarks,
    `reflection_chunk_size=8192` was a better speed/memory trade-off than the default 2048
    for typical models: the streamed backend's forward pass then costs about 1.2× the
    dense time instead of 2×.

## Scaling

![Peak GPU memory and time of the F_protein backends](../images/backend_scaling.png)

Forward + backward pass (gradients with respect to coordinates) on 31 PDB entries with 21
space groups (P1 to F432), 439 to 34,489 atoms and 3k to 711k reflections, on one H100
(94 GiB). The dense backend's memory grows with N(reflections) × N(atoms) × N(symmetry
operators) until it runs out of memory (above about 10⁹–10¹⁰ in these units). The tiled
backends ran every entry, peaking at 24.5 GiB (streamed) and 5.1 GiB (compiled) with
`reflection_chunk_size=8192`, or 6.3 and 3.4 GiB with the default 2048.

Inputs and outputs still scale with the number of reflections, and the bulk-solvent mask
and `inspect_data` have their own (grid-sized) memory cost.

## Compile time of `"compiled"`

The first call compiles the tile kernels, which can take minutes. The cost grows with the
number of symmetry operators: on an H100, roughly 10–60 s for space groups with up to 9
operators and about 500 s for F432 (96 operators).

It recompiles for every new *signature*, for example:

- with vs. without gradients (a `torch.no_grad()` evaluation after training compiles again),
- B-factors or occupancies requiring grad or not,
- a different model, or a different size of the last tile.

Compiled kernels are cached only within the Python process (plus PyTorch's on-disk
Inductor cache, which speeds up later compilations). Its speed advantage also shrinks with
many symmetry operators: with 24–48 operators it runs at about the dense speed, because the
loop over operators is unrolled. Use `"compiled"` for long refinements where the compilation
is amortized, and `"streamed"` for short or one-off calculations.

The compiled backend needs a working CUDA `torch.compile` setup (a C compiler, CUDA headers
and `ptxas`); see [Installation](../installation.md#optional-toolchain-for-the-compiled-backend).

## The `fullsf_tensor` dense fallback

`sfc.fullsf_tensor` is the table of atomic scattering factors for every atom and reflection
(shape [N_atoms, N_ASU]), which is exactly what the tiled backends avoid building. It is
created lazily: **reading or assigning `fullsf_tensor` caches the full table and switches
`calc_fprotein` back to the dense calculation**, with its memory cost, so that in-place
edits of the table keep working. A `UserWarning` is issued when this happens:

```text
UserWarning: Reading `fullsf_tensor` caches the per-atom scattering table (488, 3255)
(0.01 GiB), so `calc_fprotein` now uses the dense calculation instead of
fprotein_backend='streamed', with the dense memory cost. Set `fullsf_tensor = None`
to return to the tiled backend.
```

Assign `sfc.fullsf_tensor = None` to drop the table and return to the tiled backend.

## Other notes

- **Do not modify inputs before backward.** The tiled backends recompute tiles from the
  inputs during backward, so changing coordinates, B-factors or `Hasu_array` in place
  between the forward and the backward pass gives wrong gradients.
- **Batches.** [`calc_fprotein_batch`](batch.md) always uses the dense calculation, in
  partitions of `PARTITION` models, without switching `calc_fprotein` back to dense.
- **CPU.** The streamed backend also bounds memory on the CPU; the compiled backend is
  CUDA-only (it raises a `ValueError` on other devices).
- **Calling the backends directly.** The underlying functions
  [`F_protein`][SFC_Torch.Fmodel.F_protein],
  [`f_protein_streamed`][SFC_Torch.streaming.f_protein_streamed] and
  [`f_protein_compiled`][SFC_Torch.compiled.f_protein_compiled] work on plain tensors; see
  the [API reference](../api/backends.md).
