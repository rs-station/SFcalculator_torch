# Core concepts

This page explains what SFcalculator computes and the vocabulary used in the rest of the
guide. If you are a crystallographer, most of it will be familiar; the boxes point out the
choices specific to SFcalculator.

## The model structure factor

For each reflection with Miller index \(\mathbf{h} = (h, k, l)\), SFcalculator computes

\[
F_\text{model}(\mathbf{h}) = k_\text{iso}\,
\exp\!\bigl(-2\pi^2\,\mathbf{s}^\mathsf{T} U_\text{aniso}\,\mathbf{s}\bigr)\,
\bigl(F_\text{protein}(\mathbf{h}) + k_\text{mask}\,F_\text{mask}(\mathbf{h})\bigr),
\]

where \(\mathbf{s}\) is the reciprocal-space vector of \(\mathbf{h}\) and
\(k_\text{total} = k_\text{iso}\exp(-2\pi^2\mathbf{s}^\mathsf{T}U_\text{aniso}\mathbf{s})\).
The three ingredients are computed by three methods:

| Term | Method | Stored in |
|---|---|---|
| \(F_\text{protein}\): the atomic model | [`calc_fprotein`][SFC_Torch.Fmodel.SFcalculator.calc_fprotein] | `Fprotein_HKL` / `Fprotein_asu` |
| \(F_\text{mask}\): the bulk solvent | [`calc_fsolvent`][SFC_Torch.Fmodel.SFcalculator.calc_fsolvent] | `Fmask_HKL` / `Fmask_asu` |
| \(F_\text{model}\): scaled total | [`calc_ftotal`][SFC_Torch.Fmodel.SFcalculator.calc_ftotal] | `Ftotal_HKL` / `Ftotal_asu` |

All three are complex `torch.complex64` tensors, one entry per reflection.

### F_protein: direct summation

\[
F_\text{protein}(\mathbf{h}) = \sum_{g}\sum_{j} o_j\, f_j(\mathbf{h})\,
T_j(\mathbf{h}_g)\,\exp\!\bigl(2\pi i\,\mathbf{h}\cdot(R_g\mathbf{x}_j + \mathbf{t}_g)\bigr)
\]

The sum runs over the atoms \(j\) of the model (the asymmetric unit) and the symmetry
operators \((R_g, \mathbf{t}_g)\) of the space group. \(\mathbf{x}_j\) are fractional
coordinates, \(o_j\) occupancies, \(f_j\) atomic scattering factors and \(T_j\) the
Debye-Waller factor: \(\exp(-B_j\,d^{*2}/4)\) for isotropic atoms, or
\(\exp(-2\pi^2\,\mathbf{h}_g^\mathsf{T} U^*_j\,\mathbf{h}_g)\) for atoms with an anisotropic
\(U\) (ANISOU) record.

!!! note "Direct summation, not FFT"
    SFcalculator sums over atoms explicitly instead of sampling a density map and
    Fourier-transforming it. This is exact (no grid or aliasing errors) and its gradients
    are simple, but its cost grows with N(atoms) × N(reflections) × N(symmetry operators).
    The [large-model backends](large-models.md) keep the memory bounded.

The atomic scattering factors are the IT92 X-ray form factors, plus the anomalous
\(f' + i f''\) (Cromer-Liberman) when `anomalous=True`, or electron form factors in
[cryo-EM mode](cryoem.md).

### F_mask: the bulk-solvent mask

Roughly half of a protein crystal is disordered solvent, which contributes to the
low-resolution reflections. SFcalculator models it with a solvent mask that is itself
computed from the model, in a differentiable way:

1. The low-resolution part (\(d \ge\) `dmin_mask`, 5 Å by default) of \(F_\text{protein}\)
   is expanded to P1 and Fourier-transformed to a blurred density map on a grid.
2. Grid points below the `solventpct` quantile of the map are solvent. A steep sigmoid
   (`exponent`) makes this a smooth, almost binary mask.
3. The mask is Fourier-transformed back to give \(F_\text{mask}\), which is set to zero for
   reflections with \(d \le\) `dmin_nonzero` (3 Å by default).

The solvent fraction and grid size come from
[`inspect_data`][SFC_Torch.Fmodel.SFcalculator.inspect_data], or you can pass them
explicitly.

!!! info "How this differs from refinement programs"
    PHENIX and REFMAC build a binary mask from atomic radii with a probe and shrink step,
    and fit \(k_\text{sol}\), \(B_\text{sol}\). SFcalculator's mask is smoother and fits a
    free \(k_\text{mask}\) per resolution bin. This is why its R factors are typically
    about 0.01–0.02 higher than those of refinement programs for the same model; see
    [Validation](validation.md#r-factors-compared-with-refinement-programs).

### Scales

The scales are fitted per **resolution bin**:

- \(k_\text{iso}\): overall scale (a single number per bin),
- \(k_\text{mask}\): weight of the solvent contribution,
- \(U_\text{aniso}\): 6 parameters \((U_{11}, U_{22}, U_{33}, U_{12}, U_{13}, U_{23})\) of an
  anisotropic correction.

They are stored as lists of tensors, `sfc.kisos`, `sfc.kmasks` and `sfc.uanisos`, with one
entry per bin. [`init_scales`][SFC_Torch.Fmodel.SFcalculator.init_scales] initializes
them analytically (Afonine et al., 2013) and
[`get_scales_adam`][SFC_Torch.Fmodel.SFcalculator.get_scales_adam] or
[`get_scales_lbfgs`][SFC_Torch.Fmodel.SFcalculator.get_scales_lbfgs] refine them by
gradient descent against the observed amplitudes. See
[Structure factors and scaling](structure-factors.md).

## Miller indices: reciprocal ASU vs. HKL list

SFcalculator keeps two lists of Miller indices:

`Hasu_array`
:   All unique reflections of the **reciprocal asymmetric unit** up to `dmin`,
    excluding systematic absences. \(F_\text{protein}\) is always computed for this list
    (`Fprotein_asu`), because the solvent mask needs a complete set of low-resolution terms.

`HKL_array`
:   The reflections of your **data** (from an MTZ or SF-CIF), mapped to the ASU, in the
    order of the file after dropping missing values. It is a subset of `Hasu_array`.
    With data, results are given for this list (`*_HKL` attributes) and line up with
    `sfc.Fo`, `sfc.free_flag` and the other per-reflection arrays.

Without data (`SFcalculator(model, dmin=2.0)`), `HKL_array` is `None` and all results are
in the `*_asu` attributes.

## Resolution bins

Reflections are assigned to `n_bins` (default 10) resolution bins with the logarithmic
binning of Urzhumtsev et al. (2009): two narrow low-resolution bins with at least 100
reflections each, and logarithmically spaced bins beyond. The bin of each reflection is
`sfc.bins`, and the labels (d ranges in Å) are `sfc.bin_labels`. Empty bins are dropped,
so `sfc.n_bins` can be smaller than requested.

## Experimental data, free set and outliers

With `set_experiment=True` (the default when data are given), the calculator reads:

| Attribute | Content |
|---|---|
| `Fo`, `SigF` | Observed amplitudes and their sigmas (tensors) |
| `free_flag` | Boolean array, `True` for the test (free) set: `freeflag` column == `testset_value` |
| `Eo` | Normalized amplitudes, per resolution bin |
| `centric`, `epsilon` | Centric flags and multiplicity (epsilon) factors |
| `Outlier` | Boolean array of reflections excluded from scaling and R factors |

**Wilson outliers** follow Read (1999): reflections with normalized amplitude
\(|E| > 4.89\) (centric) or \(|E| > 3.72\) (acentric) are improbably strong for a Wilson
distribution and are flagged, as are non-positive amplitudes.

## R factors

\[
R = \frac{\sum_\mathbf{h} \bigl|F_o(\mathbf{h}) - |F_\text{model}(\mathbf{h})|\bigr|}{\sum_\mathbf{h} F_o(\mathbf{h})}
\]

**R_work** sums over the working set and **R_free** over the test set, both excluding
outliers. [`get_rfactors`][SFC_Torch.Fmodel.SFcalculator.get_rfactors] returns them as
tensors, so R_work can be used directly as a (non-smooth) loss. If the data have no free-flag
column, every reflection is in the working set and R_free is `NaN`.

## References

- P. V. Afonine et al., *Bulk-solvent and overall scaling revisited: faster calculations, improved results*, Acta Cryst. D69, 625–634 (2013).
- A. Urzhumtsev et al., *On the use of logarithmic scales for analysis of diffraction data*, Acta Cryst. D65, 1283–1291 (2009).
- R. J. Read, *Detecting outliers in non-redundant diffraction data*, Acta Cryst. D55, 1759–1764 (1999).
- B. Rupp, *Biomolecular Crystallography*, Garland Science (2009).
