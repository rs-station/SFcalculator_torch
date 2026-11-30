# Changelog

## Unreleased (planned 0.4.0)

### New

- **Memory-bounded F_protein backends** ([#38](https://github.com/rs-station/SFcalculator_torch/pull/38),
  contributed by Joren Retel, [@jorenretel](https://github.com/jorenretel)). New `SFcalculator` arguments
  `fprotein_backend` (`"dense"`, `"streamed"`, `"compiled"`) and `reflection_chunk_size`.
  `"streamed"` processes reflections in tiles with gradient checkpointing; `"compiled"`
  additionally compiles the tiles with `torch.compile` (CUDA, first-order gradients). The
  default stays `"dense"`. The per-atom scattering table is now derived from a per-element
  table. See [Large models and memory](guide/large-models.md).
- `packingscore_voxelgrid_torch` takes a `grid_chunk_size` argument and renders the grid in
  chunks ([#41](https://github.com/rs-station/SFcalculator_torch/pull/41)).
- `SFC_Torch.mask.mask_cutoff` factors out the solvent-mask threshold
  ([#41](https://github.com/rs-station/SFcalculator_torch/pull/41)).
- New documentation site with a user guide, tutorials and API reference.

### Changed

- Reading or assigning `fullsf_tensor` with a tiled backend now issues a `UserWarning`,
  because it switches `calc_fprotein` back to the dense calculation; assign
  `fullsf_tensor = None` to return to the tiled backend. `calc_fprotein_batch` no longer
  caches the table, so it no longer switches the calculator back to dense
  ([#40](https://github.com/rs-station/SFcalculator_torch/pull/40)).
- **Python 3.10 or newer is required** (Python 3.9 dropped); CI tests NumPy 1.26 and 2.4
  ([#39](https://github.com/rs-station/SFcalculator_torch/pull/39)).

### Fixed

- **Solvent-mask gradients**: the mask cutoff (a quantile of the map) is detached, so the
  gradient of F_model with respect to the coordinates no longer jumps between nearly
  identical inputs. Forward values are unchanged
  ([#41](https://github.com/rs-station/SFcalculator_torch/pull/41)).
- **Deterministic solvent mask** on grids with more than 5 million voxels (an evenly spaced
  subsample replaces a random one for the quantile)
  ([#41](https://github.com/rs-station/SFcalculator_torch/pull/41)).
- **`get_scales_lbfgs` no longer ends with NaN or much worse scales**: a step that makes
  the scales or F_model non-finite, or increases the objective, is reverted with a warning
  ([#41](https://github.com/rs-station/SFcalculator_torch/pull/41)).
- **`inspect_data` memory is bounded** for large, high-symmetry unit cells (previously up to
  64 GiB for a 182 Å I432 cell) ([#41](https://github.com/rs-station/SFcalculator_torch/pull/41)).

## 0.3.3 and earlier

See the [GitHub releases](https://github.com/rs-station/SFcalculator_torch/releases) and
the [commit history](https://github.com/rs-station/SFcalculator_torch/commits/master).
