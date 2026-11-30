# Validation and performance

How accurate is SFcalculator, and how fast? This page summarizes a benchmark on 31 PDB
entries run for the release that introduced the memory-bounded backends (0.4.0). The
manuscript ([Li, Dalton & Hekstra, 2025](https://doi.org/10.1101/2025.01.12.632630))
reports a larger comparison against PHENIX on 868 entries.

## The benchmark set

31 X-ray entries chosen to cover 21 space groups (P1 to F432, 1 to 96 symmetry operators),
439 to 34,489 atoms, resolutions of 1.0 to 2.8 Å and 3.2k to 711k observed reflections,
including 3X2I, 3K0N and 4PKF from the manuscript. Models and data were taken from
[PDB-REDO](https://pdb-redo.eu) (`FP`/`SIGFP`, test set `FREE == 0`), and all calculations
ran on one NVIDIA H100 (94 GiB) with PyTorch 2.7.

## Accuracy of F_protein

- Against an independent structure-factor calculation (gemmi FFT, IT92 form factors),
  \(F_\text{protein}\) agrees with a correlation of 1.0000000 and a relative RMS
  difference of 1–6 × 10⁻⁵ for all 31 entries, in every resolution bin.
- The three backends agree to float32 precision: relative differences of ≤ 2 × 10⁻⁷
  (streamed, which runs the same arithmetic) and ≤ 1.4 × 10⁻⁵ (compiled, which reformulates
  it in real arithmetic). Gradients with respect to coordinates, B-factors and occupancies
  agree to ≤ 1.4 × 10⁻⁶ (streamed) and ≤ 2.4 × 10⁻⁵ (compiled).
- R factors agree to better than 2 × 10⁻⁵ between backends, with the same scale fit:

![R factors of the streamed and compiled backends vs. the dense backend](../images/backends_rfactors.png)

## R factors compared with refinement programs

With the default bulk-solvent mask and scale fit, SFcalculator's R_free is on average
**0.020 higher** than the R_free reported by PDB-REDO/REFMAC for the same model and data
(interquartile range 0.015–0.025; R_work +0.022). The manuscript observed the same offset
against PHENIX. We traced the gap entry by entry to three causes, none of which is an error
in the structure factor calculation:

![Attribution of the R_free gap between SFcalculator and REFMAC](../images/rfree_gap.png)

1. **Bulk-solvent model** (all entries, median −0.014 in R_free when replaced).
   REFMAC and PHENIX use a binary mask built from atomic radii with a probe and a shrink
   step. SFcalculator's smooth, quantile-thresholded mask fits the low-resolution data
   less well: with a probe/shrink mask (followed by SFcalculator's own per-bin
   \(k_\text{mask}\) fit) the gap closes, mostly at d > 6 Å. Tuning SFcalculator's mask
   parameters (`solventpct`, `exponent`, `dmin_mask`) changes R_free by less than 0.001.
2. **Riding hydrogens** (all entries, median −0.004 in R_free, −0.011 in R_work).
   REFMAC refines with riding hydrogens and removes them from the deposited file.
   Adding them back (e.g. with gemmi or your refinement program) lowers SFcalculator's R
   factors accordingly.
3. **TLS bookkeeping** (5 of 31 entries, −0.02 to −0.05). For some TLS-refined entries the
   B-factors in the model file are only the residual part: the TLS contribution is not
   folded into the B-factors or ANISOU records. This explains the four largest outliers.
   If your model was refined with TLS, use a file with total B-factors (for example
   PDB-REDO's `_final_tot.pdb`, or fold the TLS tensors from the header with your
   refinement program).

After the three corrections, SFcalculator reproduces REFMAC's R_free to a median of −0.003
(IQR −0.005 to 0.000). Scaling and the R-factor definition contribute nothing: feeding
REFMAC's own \(F_\text{calc}\) through SFcalculator's scaling reproduces the reported
R values.

!!! tip "Practical consequences"
    - Compare R factors between SFcalculator runs, not against values from another program.
    - Expect a higher R at low resolution, where the bulk solvent matters most.
    - Always follow `init_scales` with `get_scales_adam` or `get_scales_lbfgs`; the
      analytical initial scales leave R_free about 0.01 higher.

## Speed and memory

![Peak GPU memory and time of the F_protein backends](../images/backend_scaling.png)

Ratios to the dense backend (geometric mean over the 27 entries where dense fits in
memory; forward pass of `calc_fprotein`, backward pass for gradients with respect to
coordinates):

| Backend, tile size | Forward time | Backward time | Peak memory |
|---|---|---|---|
| streamed, 2048 | 1.96× | 3.70× | 0.07× |
| streamed, 8192 | 1.17× | 2.32× | 0.24× |
| compiled, 2048 | 0.27× | 0.79× | 0.03× |
| compiled, 8192 | 0.21× | 0.59× | 0.04× |

- The **dense** backend needs about 24 GiB for a forward pass at
  N(reflections) × N(atoms) = 5 × 10⁸. On a 94 GiB GPU it runs out of memory for the four
  largest entries (≥ 4 × 10⁹), and in the backward pass for a fifth (1.1 × 10⁹), consistent with the ~10⁹ limit on an 80 GB A100 reported in
  the manuscript. Its backward memory also grows with the number of symmetry operators.
- The **streamed** backend ran every entry, up to 34,489 atoms × 714k reflections in
  P2₁2₁2₁, within 6.3 GiB (forward + backward, tile size 2048), at about twice the dense
  time.
- The **compiled** backend is up to 16× faster than dense and uses about 3% of its
  memory, after a one-time compilation of 10 s to several minutes (see
  [Large models](large-models.md#compile-time-of-compiled)). Its advantage shrinks with
  many symmetry operators.

## Known limitations

- The bulk-solvent model is simpler than those of refinement programs (see above).
- `get_scales_lbfgs` can be sensitive to tiny changes of the inputs (LBFGS on these
  parameters is ill-conditioned); its steps are guarded and reverted when they diverge.
  `get_scales_adam` with a fixed NumPy seed is reproducible to about 10⁻⁵ in R.
- Hydrogens, TLS and alternate conformations are used exactly as they appear in the model
  file.
