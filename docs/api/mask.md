# Solvent mask

The bulk-solvent mask used by `SFcalculator.calc_fsolvent` is built in three steps:
[`reciprocal_grid`][SFC_Torch.mask.reciprocal_grid] places the low-resolution F_protein
on a reciprocal-space grid, [`rsgrid2realmask`][SFC_Torch.mask.rsgrid2realmask] Fourier
transforms it and turns it into a smooth solvent mask, and
[`realmask2Fmask`][SFC_Torch.mask.realmask2Fmask] transforms the mask back to F_mask.

::: SFC_Torch.mask
    options:
      show_root_heading: false
      show_root_toc_entry: false
      members: [reciprocal_grid, rsgrid2realmask, mask_cutoff, realmask2Fmask]
