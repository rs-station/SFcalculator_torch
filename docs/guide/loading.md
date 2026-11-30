# Loading models and data

Everything starts with an [`SFcalculator`][SFC_Torch.Fmodel.SFcalculator], built from an
atomic model and, optionally, reflection data.

The examples on these pages use PDB entry 1DUR, a small protein (488 atoms, P2₁2₁2₁,
2.0 Å) that ships with the test suite. Download the files with:

```python
import urllib.request

base = "https://raw.githubusercontent.com/rs-station/SFcalculator_torch/master/tests/data/"
for name in ["1dur.pdb", "1dur.mtz", "1dur.cif", "1dur-sf.cif"]:
    urllib.request.urlretrieve(base + name, name)
```

`1dur.mtz` has the columns `FP`, `SIGFP` and `FreeR_flag`; `1dur-sf.cif` is the deposited
structure-factor file from the PDB, with the same columns.

## The constructor

```python
import torch
from SFC_Torch import SFcalculator

sfc = SFcalculator(
    "1dur.pdb",                    # model: PDB or mmCIF path, or a PDBParser
    mtzdata="1dur.mtz",            # data: MTZ or SF-CIF path, or an rs.DataSet
    expcolumns=["FP", "SIGFP"],    # amplitude and sigma columns
    freeflag="FreeR_flag",         # free-set flag column
    testset_value=0,               # flag value of the test set
    set_experiment=True,           # read Fo, SigF, free flags
    dmin=None,                     # resolution cut in Å (default: all data)
    n_bins=10,                     # resolution bins for the scales
    device=torch.device("cpu"),    # default: first GPU if available
)
print(sfc.n_atoms, len(sfc.HKL_array), len(sfc.Hasu_array), sfc.free_flag.sum())
```

```text
488 3197 3255 271
```

(488 atoms, including 93 waters; 3,197 observed reflections; 3,255 reflections in the
reciprocal ASU to the same resolution; 271 in the test set.)

The arguments, grouped by purpose:

**Model**

`pdbmodel`
:   Path to a `.pdb` or `.cif` (mmCIF) model, or a [`PDBParser`](#the-pdbparser) object.
    Only the first model of the file is used, with all atoms, including hydrogens, waters,
    ligands and alternate conformations. Remove what you don't want beforehand, e.g. with
    [`PDBParser.selection`][SFC_Torch.io.PDBParser.selection].

**Reflections**

`mtzdata`
:   Path to an `.mtz` file, an `.cif` structure-factor file (SF-CIF, as deposited in the
    PDB), or a `reciprocalspaceship.DataSet`. Reflections with missing values in
    `expcolumns` and systematic absences are dropped, and the indices are mapped to the
    reciprocal ASU. If the data's unit cell or space group differs from the model's, a
    warning is logged and **the data's** cell and space group are used.

`dmin`
:   High-resolution cutoff in Å. Required when there is no `mtzdata`; with data it removes
    reflections beyond `dmin` (default: keep all).

`n_bins`
:   Number of resolution bins (default 10).

**Experimental columns**

`set_experiment`
:   If `True` (default), read the amplitudes, sigmas and free flags, and compute normalized
    amplitudes and Wilson outliers. Set it to `False` if you only want the HKL list of the
    file, e.g. to compute structure factors for the same reflections.

`expcolumns`
:   Names of the amplitude and sigma columns, default `["FP", "SIGFP"]`. SF-CIF files read
    by reciprocalspaceship use mmCIF names translated to MTZ-like ones; check
    `rs.read_cif(path).columns`. The columns must be **amplitudes**. If you have intensities,
    convert them first, e.g. with French-Wilson
    (`reciprocalspaceship.algorithms.scale_merged_intensities`); the
    [anomalous tutorial](../tutorials/anomalous_sad.ipynb) shows how.

`freeflag`, `testset_value`
:   The free-set column (`"FreeR_flag"` for CCP4, `"R-free-flags"` for PHENIX,
    `"FREE"` for PDB-REDO) and the value that marks the test set (`0` for CCP4 conventions,
    `1` for PHENIX). If the column does not exist, a warning is logged and all reflections
    are used as the working set.

**Physics**

`mode`
:   `"xray"` (default) or `"cryoem"` for electron scattering factors; see
    [Cryo-EM mode](cryoem.md).

`anomalous`, `wavelength`
:   Include f′ and f″; see [Anomalous scattering](anomalous.md).

**Computation**

`device`
:   `torch.device` for all tensors. Default: `cuda:0` if available, else CPU.

`fprotein_backend`, `reflection_chunk_size`
:   How \(F_\text{protein}\) is computed (`"dense"`, `"streamed"` or `"compiled"`); see
    [Large models and memory](large-models.md).

### Without data

To compute structure factors of a model on its own, give a resolution instead of data:

```python
sfc = SFcalculator("1dur.pdb", dmin=2.5, device=torch.device("cpu"))
print(sfc.HKL_array, len(sfc.Hasu_array))
```

```text
None 1747
```

Results are then stored in `Fprotein_asu`, `Fmask_asu` and `Ftotal_asu`, for the indices in
`Hasu_array`.

### From reciprocalspaceship objects

`mtzdata` also accepts an `rs.DataSet`, which lets you prepare the data in Python first
(select columns, cut resolution, convert intensities):

```python
import reciprocalspaceship as rs

ds = rs.read_mtz("1dur.mtz")
ds = ds.loc[ds.compute_dHKL()["dHKL"] >= 2.5]          # keep d >= 2.5 Å
sfc = SFcalculator("1dur.pdb", ds, expcolumns=["FP", "SIGFP"], device=torch.device("cpu"))
```

(Equivalently, pass `dmin=2.5` with the file path.)

!!! warning "The DataSet is modified"
    `SFcalculator` drops missing values and maps the indices to the ASU **in place** on the
    DataSet you pass. Pass a copy (`ds.copy()`) if you need the original afterwards.

## Useful attributes

After construction, the calculator exposes:

| Attribute | Type | Content |
|---|---|---|
| `atom_pos_orth` | tensor [N_atoms, 3] | Cartesian coordinates (Å) |
| `atom_b_iso` | tensor [N_atoms] | Isotropic B-factors (Å²) |
| `atom_aniso_uw` | tensor [N_atoms, 3, 3] | Anisotropic U (Å²); zeros for isotropic atoms |
| `atom_occ` | tensor [N_atoms] | Occupancies |
| `atom_name`, `cra_name` | list of str | Element symbols; "chain-index-residue-atom" labels |
| `unit_cell`, `space_group` | gemmi objects | Cell and space group (settable) |
| `HKL_array`, `Hasu_array` | int arrays [N, 3] | Data reflections; reciprocal ASU |
| `dHKL`, `bins`, `bin_labels` | arrays / list | Resolution (Å), bin index, bin labels |
| `Fo`, `SigF`, `free_flag`, `Outlier` | tensors / bool arrays | Experimental data (with `set_experiment`) |

The four model tensors can be replaced by tensors of the same shape (for example,
coordinates that require gradients), either by assignment or by passing them to
[`calc_fprotein`][SFC_Torch.Fmodel.SFcalculator.calc_fprotein].

## The PDBParser

[`PDBParser`][SFC_Torch.io.PDBParser] is the model reader behind `SFcalculator`. It stores a
model as flat NumPy arrays (one entry per atom) and can select atoms, change coordinates or
B-factors, and write PDB or mmCIF files:

```python
from SFC_Torch import PDBParser

model = PDBParser("1dur.pdb")
print(len(model.atom_pos), model.spacegroup.hm, model.cell)
print(model.sequence)
```

```text
488 P 21 21 21 <gemmi.UnitCell(30.52, 37.75, 39.37, 90, 90, 90)>
AYVINDSCIACGACKPECPVNCIQEGSIYAIDADSCIDCGSCASVCPVGAPNPED
```

Select atoms with a [gemmi selection](https://gemmi.readthedocs.io/en/latest/analysis.html#selections)
or with a list of indices:

```python
ca_atoms = model.selection("//*/*/CA")       # all CA atoms: 55
segment = model.selection("//A/10-20")      # residues 10-20 of chain A: 71 atoms

# drop waters, using the "chain-index-residue-atom" labels
keep = [i for i, cra in enumerate(model.cra_name) if cra.split("-")[2] != "HOH"]
no_water = model.from_atom_slices(keep)     # 395 atoms

sfc = SFcalculator(no_water, "1dur.mtz", device=torch.device("cpu"))
```

Pass a `PDBParser` to `SFcalculator` to use an edited model without writing it to disk. The
[PDBParser tutorial](../tutorials/pdbparser.ipynb) shows the rest of its features.
