# Anomalous scattering

Near an absorption edge, atomic scattering factors acquire a wavelength-dependent
correction, \(f = f_0 + f' + i f''\). The imaginary part breaks Friedel's law, so that
\(|F(\mathbf{h})| \ne |F(-\mathbf{h})|\): the basis of SAD/MAD phasing and of anomalous
difference maps.

With `anomalous=True`, SFcalculator adds \(f'\) and \(f''\) from the Cromer-Liberman
calculation (as implemented in gemmi) for every element at the given wavelength, and treats
the two Friedel mates of each acentric reflection as separate reflections.

```python
sfc = SFcalculator(
    "7lvc.pdb", ds,                     # ds: rs.DataSet with stacked Friedel mates, see below
    expcolumns=["F", "SIGF"],
    anomalous=True,
    wavelength=1.892,                   # Å
)
```

## Wavelength

The wavelength is needed to compute \(f'\) and \(f''\). Give it with the `wavelength`
argument (recommended). Otherwise it is read from the `WAVELENGTH OR RANGE` record of the
PDB header (`REMARK 200`); if both are available and differ by more than 0.05 Å, a warning
is logged and the argument is used. If no wavelength is found, the constructor raises an
error.

A warning that the wavelength can't be found in the MTZ file is expected and harmless when
you pass `wavelength`.

## Preparing anomalous data

SFcalculator expects **one amplitude column with one row per Friedel mate**, i.e. the
"stacked" format of reciprocalspaceship, and maps the rows to the *anomalous* reciprocal
ASU (Friedel-minus reflections get their own Miller indices, \(-\mathbf{h}\)). Data usually
come as two columns per reflection, \(F(+)\) and \(F(-)\) (or \(I(+)\), \(I(-)\)), so:

1. **Stack** the Friedel mates with `rs.DataSet.stack_anomalous()`, which turns `F(+)`/`F(-)`
   style columns into a single column with twice as many rows.
2. If you have intensities, convert them to amplitudes with French-Wilson, e.g.
   `reciprocalspaceship.algorithms.scale_merged_intensities`.

```python
import reciprocalspaceship as rs
from reciprocalspaceship.algorithms import scale_merged_intensities

ds = rs.read_cif("7lvc-sf.cif")          # I(+), SIGI(+), I(-), SIGI(-), FreeR_flag
ds = ds.stack_anomalous()                # -> I, SIGI, one row per Friedel mate
ds = scale_merged_intensities(ds, "I", "SIGI", mean_intensity_method="anisotropic")
# -> adds FW-I, FW-SIGI, FW-F, FW-SIGF
```

SFcalculator rejects intensity columns and unstacked Friedel columns with an explicit error
message. The [anomalous tutorial](../tutorials/anomalous_sad.ipynb) runs these steps on
the 7LVC selenomethionine SAD data, including an anomalous difference map.

## Notes

- Anomalous scattering is only available in X-ray mode.
- \(F_\text{protein}\), \(F_\text{mask}\) and \(F_\text{model}\) are computed for the
  anomalous ASU, where \(\mathbf{h}\) and \(-\mathbf{h}\) are distinct reflections.
- Without `anomalous=True`, both Friedel mates map to the same ASU index, so pass merged
  (non-anomalous) amplitudes to a non-anomalous calculator.
