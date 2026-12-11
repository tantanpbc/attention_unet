# Attention U-Net ablation 2 — spatial decoder conditioning

Does a spatially varying decoder signal help the gates locate the pancreas? The experiment compares the released model against the same model with spatially averaged decoder context. Higher Dice or recall together with stronger pancreas-versus-background attention separation would support the proposed mechanism. [Research plan](../../attention-unet-research-plan.md) · [Paper, Sections 1.2 and 2](https://arxiv.org/html/1804.03999v3#S2)

## Methods

The global-context control averages each channel of the decoder gate input across its three spatial axes, then broadcasts the value over the original grid before both gate projections at each of three skip levels. The local encoder input can still generate spatially varying attention. Both variants have 6,472,784 trainable parameters and retain the two sigmoid heads at each skip, trilinear gate resampling, and four-scale prediction fusion.

The five validation-selected spatial checkpoints came from ablation 1. Five new global-context fits trained from scratch on the same NIH Pancreas-CT v2 folds and seed, with 56 training, 8 validation, and 16 test patients per fold. Both variants use the same 2 mm processing, random crops and augmentation, batch size 2, TF32, 1,000-epoch Adam schedule, and fused Dice loss. The highest full-volume validation Dice among checks every 10 epochs selected each checkpoint, with earliest-epoch tie breaking. All checkpoints were frozen before scoring.

The held-out masks were predicted by averaging logits with 50% overlapping tiles. In a second pass, each of the six sigmoid maps was interpolated to the tile grid and averaged over overlap. Per head, separation is mean attention inside the reference pancreas minus mean attention outside it within 10 mm. The patient summary weights all six heads equally. For each volume, the masks with and without attention logging matched exactly.

## Measured held-out results

Arm values are means ± sample standard deviations. Differences subtract the global control from the spatial arm. Intervals are 95% paired percentile bootstrap intervals from 20,000 patient resamples within the five fixed folds.

| Metric | Spatial context | Global context | Paired difference and 95% CI | Pairs |
| --- | ---: | ---: | ---: | ---: |
| Dice | 0.7825 ± 0.1073 | 0.7626 ± 0.1287 | +0.0198 [+0.0092, +0.0316] | 80 |
| Recall | 0.7860 ± 0.1515 | 0.7623 ± 0.1716 | +0.0238 [+0.0104, +0.0382] | 80 |
| Precision | 0.8057 ± 0.0827 | 0.7970 ± 0.0861 | +0.0086 [+0.0000, +0.0176] | 80 |
| Symmetric mean surface distance (mm) | 2.299 ± 1.733 | 3.167 ± 6.374 | -0.869 [-2.108, -0.112] | 80 |
| Pancreas–background attention separation | 0.1694 ± 0.0341 | 0.0713 ± 0.0149 | +0.0980 [+0.0926, +0.1030] | 80 |

Empty predictions, spatial/global, were 0/0. Empty masks use zero overlap and undefined surface distance. Lower distance favors the spatial variant when its delta is negative.

![Paired differences in Dice and attention separation, with 95% intervals and per-fold points](paired_effects.png)

| Outer fold | Mean Dice difference | Mean attention separation difference |
| --- | ---: | ---: |
| 0 | +0.0330 | +0.0783 |
| 1 | +0.0449 | +0.0823 |
| 2 | +0.0339 | +0.1201 |
| 3 | -0.0167 | +0.1102 |
| 4 | +0.0041 | +0.0992 |

## Compute

Both variants were timed on A5000 device 0 after a warm-up volume for each fit. Timing covers CT-to-mask inference from an already normalized volume. Attention logging ran separately.

| Arm | Parameters | Inference s/volume | Peak allocated GiB | Peak reserved GiB | Max training allocated GiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Spatial decoder context | 6,472,784 | 0.880 ± 0.270 | 1.964 ± 0.000 | 2.801 ± 0.000 | 6.647 |
| Global decoder context | 6,472,784 | 0.878 ± 0.273 | 1.964 ± 0.000 | 2.801 ± 0.000 | 6.647 |

## Interpretation and limitations

Spatial decoder conditioning improved Dice on these held-out patients. The secondary recall comparison favors spatial decoder conditioning. The attention coefficient contrast between pancreas and nearby background favors spatial conditioning.

The changes are limited to the decoder input of the gates and optional attention logging in the study adapter. The original released architecture and initialization run unchanged. The global signal is constant within each input tile and may vary between tiles. Attention separation is an auxiliary measurement of the learned masks, and individual heads can exchange roles across fits. The intervals describe patient sampling conditional on this single seeded training setup and these fixed folds. The folds' training sets overlap.

## Result files

- [Per-patient metrics and six head separations](per_case.csv) · [Paired effects and fold estimates](paired_differences.csv)
- [Protocol, environment, split, and frozen checkpoint details](reproduction.json)
