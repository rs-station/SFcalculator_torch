# Tutorials

Executed Jupyter notebooks, each self-contained: they download their data and run on a
CPU in a few minutes (pass `device=torch.device("cuda")` to use a GPU). Download a notebook with the
button at the top of its page, or find them in
[`docs/tutorials/`](https://github.com/rs-station/SFcalculator_torch/tree/master/docs/tutorials)
in the repository.

<div class="grid cards" markdown>

- **[X-ray walkthrough (1DUR)](xray_walkthrough.ipynb)**

    The complete calculation for a small crystal structure: F_protein, the solvent mask,
    scales, R factors per resolution bin, and export to MTZ and PDB.

- **[Refining coordinates with gradients](refinement.ipynb)**

    Rigid-body refinement through SFcalculator with a PyTorch optimizer, and why atomic
    refinement needs restraints.

- **[Anomalous data (7LVC, SAD)](anomalous_sad.ipynb)**

    Downloading from the PDB, French-Wilson and Friedel pairs, anomalous scattering
    factors, and calculated vs. observed Bijvoet differences.

- **[Working with PDBParser](pdbparser.ipynb)**

    Reading, selecting, editing, transforming and writing atomic models.

- **[Cryo-EM: model vs. map](cryoem.ipynb)**

    Electron scattering factors, map coefficients from a cryo-EM map, Fourier shell
    correlation, and its gradient.

</div>

The notebooks were run on a CPU with the version of SFcalculator in the repository; your
numbers may differ in the last digits.
