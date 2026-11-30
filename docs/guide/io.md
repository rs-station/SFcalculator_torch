# Files and downloads

## Reading

| Input | Formats | How |
|---|---|---|
| Atomic model | PDB (`.pdb`), mmCIF (`.cif`) | path or [`PDBParser`][SFC_Torch.io.PDBParser] passed as `pdbmodel` |
| Reflection data | MTZ (`.mtz`), SF-CIF (`.cif`) | path or `rs.DataSet` passed as `mtzdata` |

Files are read with [gemmi](https://gemmi.readthedocs.io) (models) and
[reciprocalspaceship](https://rs-station.github.io/reciprocalspaceship/) (reflections), so
anything they read can be converted: `PDBParser(gemmi_structure)` accepts a
`gemmi.Structure`, and `mtzdata` accepts any `rs.DataSet`.

## Saving models

After an optimization, write the current model with
[`SFcalculator.savePDB`][SFC_Torch.Fmodel.SFcalculator.savePDB]. It copies the current
coordinates, B-factors, U and occupancy tensors into the underlying `PDBParser` and writes
a PDB file:

```python
sfc.savePDB("1dur_refined.pdb")
```

```text
REMARK   1 CREATED WITH SFcalculator 0.3.3, 2026-11-30
REMARK   1 AUTHOR Minhuan Li
CRYST1   30.520   37.750   39.370  90.00  90.00  90.00 P 21 21 21
ATOM      1  N   ALA A   1      17.066  -1.747  15.677  1.00  6.98           N
...
```

For mmCIF, or to edit a model without a calculator, use
[`PDBParser.savePDB`][SFC_Torch.io.PDBParser.savePDB] and
[`PDBParser.saveCIF`][SFC_Torch.io.PDBParser.saveCIF]:

```python
from SFC_Torch import PDBParser
from SFC_Torch.utils import assert_numpy

model = PDBParser("1dur.pdb")
model.set_positions(assert_numpy(sfc.atom_pos_orth))
model.set_biso(assert_numpy(sfc.atom_b_iso))
model.saveCIF("1dur_refined.cif")
```

## Saving structure factors

Export any structure factor attribute as a `reciprocalspaceship` DataSet with
[`prepare_dataset`][SFC_Torch.Fmodel.SFcalculator.prepare_dataset] and write it as MTZ:

```python
ds = sfc.prepare_dataset("HKL_array", "Ftotal_HKL")   # FMODEL, PHIFMODEL columns
ds.write_mtz("1dur_fmodel.mtz")
```

To combine them with the observed data (e.g. for 2Fo−Fc maps in Coot), join on the Miller
indices with reciprocalspaceship.

## Downloading from the PDB

[`fetch_pdb`][SFC_Torch.io.fetch_pdb] downloads the sequence, models and structure-factor
file of PDB entries from the RCSB:

```python
from SFC_Torch import fetch_pdb

stats = fetch_pdb(["1dur"], "data/")      # the folder must exist
print(stats)
```

```text
   code  with_sequence  with_pdb  with_mmcif  with_sfcif  with_mtz
0  1dur              1         1           1           1         0
```

With a single ID, the files are saved directly in the output folder (`data/1dur.pdb`,
`data/1dur.cif`, `data/1dur-sf.cif`, `data/1dur.fasta`); with several IDs, they are sorted
into subfolders (`model_pdbs/`, `model_mmcifs/`, `model_sfcifs/`, `sequences/`,
`reflections/`). A summary table is saved as `fetchpdb.csv`.

!!! note "No MTZ files from the RCSB"
    `fetch_pdb` also tries the RCSB map-coefficient MTZ, which the RCSB no longer serves, so
    `with_mtz` is 0. Use the SF-CIF file (`-sf.cif`) instead: SFcalculator reads it
    directly. Check its columns with `rs.read_cif(path).columns`; deposited data may
    contain intensities only, or no free-set flags (see the [FAQ](../faq.md)).

[`fetch_pdbredo`][SFC_Torch.io.fetch_pdbredo] downloads re-refined models and data from
the [PDB-REDO databank](https://pdb-redo.eu), into `<outpath>/pdbredo_db/<id>/`:

```python
from SFC_Torch import fetch_pdbredo

fetch_pdbredo(["1dur"], "data/")
sfc = SFcalculator("data/pdbredo_db/1dur/1dur_final.pdb",
                   "data/pdbredo_db/1dur/1dur_final.mtz",
                   expcolumns=["FP", "SIGFP"], freeflag="FREE", testset_value=0)
```

PDB-REDO MTZ files have consistent `FP`/`SIGFP` amplitudes and a `FREE` test-set column,
which makes them convenient for benchmarks. For TLS-refined entries, the B-factors in
`_final.pdb` are residuals only; see [Validation](validation.md#r-factors-compared-with-refinement-programs).

Both functions record failed downloads as 0 in the returned table instead of raising an
error, so check the table.
