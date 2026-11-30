# User guide

The user guide explains how SFcalculator works and how to use it, one topic per page. The
code on these pages was run against the current version, on the small test entry 1DUR
unless noted otherwise.

<div class="grid cards" markdown>

- **[Core concepts](concepts.md)**

    The F_model formula, Miller index lists, resolution bins, bulk solvent, scales,
    R factors and outliers.

- **[Loading models and data](loading.md)**

    The `SFcalculator` constructor, file formats, data columns and free flags, and the
    `PDBParser`.

- **[Structure factors and scaling](structure-factors.md)**

    `inspect_data`, `calc_fprotein`, `calc_fsolvent`, the scale fits, `calc_ftotal`,
    R factors, normalized amplitudes and export.

- **[Gradients and optimization](gradients.md)**

    Losses, optimization loops, what is and isn't differentiable.

- **[Large models and memory](large-models.md)**

    The `dense`, `streamed` and `compiled` backends, tile sizes and compile cost.

- **[Anomalous scattering](anomalous.md)**

    f′ and f″, wavelengths, and preparing Friedel pairs.

- **[Cryo-EM mode](cryoem.md)**

    Electron scattering factors, structure factors from maps, and map-model FSC.

- **[Batches of models](batch.md)**

    Structure factors of ensembles in one call.

- **[Files and downloads](io.md)**

    Saving models and structure factors, and downloading from the PDB and PDB-REDO.

- **[Validation and performance](validation.md)**

    Accuracy, R factors compared with refinement programs, speed and memory.

</div>
