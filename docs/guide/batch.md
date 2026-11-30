# Batches of models

Ensemble methods and generative models often produce many coordinate sets for the same
molecule. The batch methods compute structure factors for all of them at once, sharing
everything except the coordinates (atom types, B-factors, occupancies, scales).

```python
import torch
from SFC_Torch import SFcalculator

sfc = SFcalculator("1dur.pdb", "1dur.mtz", expcolumns=["FP", "SIGFP"],
                   device=torch.device("cpu"))
sfc.inspect_data()
sfc.calc_fprotein()
sfc.calc_fsolvent()
sfc.get_scales_adam()

n_models = 8
xyz_batch = sfc.atom_pos_orth + 0.2 * torch.randn(n_models, sfc.n_atoms, 3)

fprotein_batch = sfc.calc_fprotein_batch(xyz_batch, Return=True, PARTITION=4)
fmask_batch = sfc.calc_fsolvent_batch(Return=True, PARTITION=4)
ftotal_batch = sfc.calc_ftotal_batch()
print(ftotal_batch.shape)
```

```text
torch.Size([8, 3197])
```

| Method | Input | Sets |
|---|---|---|
| [`calc_fprotein_batch`][SFC_Torch.Fmodel.SFcalculator.calc_fprotein_batch] | coordinates [N_batch, N_atoms, 3] | `Fprotein_HKL_batch` (`Fprotein_asu_batch`) |
| [`calc_fsolvent_batch`][SFC_Torch.Fmodel.SFcalculator.calc_fsolvent_batch] | — (uses the batch F_protein) | `Fmask_HKL_batch` (`Fmask_asu_batch`) |
| [`calc_ftotal_batch`][SFC_Torch.Fmodel.SFcalculator.calc_ftotal_batch] | — (uses the current scales) | `Ftotal_HKL_batch` (`Ftotal_asu_batch`) |

All outputs have shape [N_batch, N_HKL] (or [N_batch, N_ASU] without data) and are
differentiable with respect to the coordinates.

## Memory: `PARTITION`

`PARTITION` is the number of models computed at once. Memory grows linearly with
`PARTITION`, the number of atoms and the number of reflections; for example,
`PARTITION=20` takes about 21 GB for 2,400 atoms and 24,000 reflections. Larger values are
faster for `calc_fprotein_batch`; for `calc_fsolvent_batch` about 10 is optimal.

!!! note
    `calc_fprotein_batch` always uses the dense F_protein calculation, whatever
    `fprotein_backend` is, but it does not switch `calc_fprotein` back to the dense backend.
    For large models, lower `PARTITION`, or loop over models with `calc_fprotein`.

## Ensemble averages

For an ensemble model of the crystal, the structure factor is the average over the models.
Average the complex structure factors, then compare amplitudes with the data:

```python
f_ensemble = ftotal_batch.mean(dim=0)
r_work, r_free = sfc.get_rfactors(f_ensemble)
```

`calc_Ec` and `get_sigmaA` also accept batches, e.g. to compute \(\sigma_A\) for every
model of an ensemble.
