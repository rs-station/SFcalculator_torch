# F_protein backends

`SFcalculator.calc_fprotein` dispatches to one of three implementations, chosen with
`fprotein_backend` (see [Large models and memory](../guide/large-models.md)). They can also
be called directly on tensors. The streamed and compiled backends were contributed by
[Joren Retel](https://github.com/jorenretel)
([#38](https://github.com/rs-station/SFcalculator_torch/pull/38)).

## Dense

::: SFC_Torch.Fmodel.F_protein
    options:
      heading_level: 3

::: SFC_Torch.Fmodel.F_protein_batch
    options:
      heading_level: 3

## Streamed

::: SFC_Torch.streaming
    options:
      heading_level: 3
      members: [f_protein_streamed, check_chunk_size]
      show_root_heading: false
      show_root_toc_entry: false

## Compiled

::: SFC_Torch.compiled
    options:
      heading_level: 3
      members: [f_protein_compiled]
      show_root_heading: false
      show_root_toc_entry: false
