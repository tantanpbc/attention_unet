# Ablation 4 · Direct skip gradients

Does multiplying the direct skip gradient by the attention mask reduce background gradients and contribute to better pancreas segmentation? The hypothesis predicts a higher background-to-pancreas gradient ratio and lower held-out Dice or recall when that multiplier is set to 1. [Research plan](../../attention-unet-research-plan.md) · [Paper, Section 2, Equation 3 and Figure 3](https://arxiv.org/pdf/1804.03999#page=5)

## Methods

- The original arm uses the five validation-selected ablation 1 checkpoints. The control changes the product at both heads on each of the three gated skips to α·stopgrad(x) + (x − stopgrad(x)). This preserves the masked forward product and the local derivative through α and sets the direct feature multiplier to 1. Both arms have **6,472,784 trainable parameters**, the finest skip is ungated, and the four-scale fusion is shared.
- All five control fits use the original fixed 56/8/16 patient folds, seed 20261205, 2 mm CT grid, 160×160×96 crops, original augmentations and initializer, fused two-class Dice loss, Adam, batch size 2, TF32, and 1,000 epochs (28,000 updates). Validation checks run every 10 epochs with full-volume average-logit tiling at 50% overlap. Ties for best mean Dice go to the earliest epoch.
- The gradient probe uses both rules at identical original weights for 40 paired inner-validation fold–patient entries. For each label-free tile, calculate the fused Dice gradient with respect to each attention block's input on the skip route. Form a channel L2 norm, lift it to the 2 mm tile grid by trilinear interpolation, and average in overlap areas. Compare the mean in pancreas and within a 10 mm Euclidean shell outside the reference pancreas. Both rules passed the analytic gradient check and produced identical fused logits on every probe tile.
- Scoring started after freezing all ten selected weights. Both arms were scored on A5000 GPU 3 with one full-volume warm-up per checkpoint. Empty predictions have undefined ASSD. The paired 95% test intervals resample patients within the fixed folds 20,000 times. The gradient intervals average repeated appearances of each validation patient before resampling the unique patients.

## Held-out segmentation and computation

Values are mean ± patient SD. Paired estimates show the control minus the original with 95% intervals.

| Metric | Original | Unit skip gradient | Paired difference | Pairs |
|---|---:|---:|---:|---:|
| Dice | 0.7825 ± 0.1073 | 0.7685 ± 0.1177 | -0.0140 [-0.0254, -0.0026] | 80 |
| Recall | 0.7860 ± 0.1515 | 0.7623 ± 0.1598 | -0.0237 [-0.0393, -0.0081] | 80 |
| Precision | 0.8057 ± 0.0827 | 0.8068 ± 0.0888 | +0.0011 [-0.0067, +0.0088] | 80 |
| ASSD (mm) | 2.299 ± 1.733 | 2.533 ± 3.070 | +0.234 [-0.139, +0.751] | 80 |
| Inference (s / patient) | 0.882 ± 0.270 | 0.877 ± 0.280 | -0.006 [-0.011, -0.000] | 80 |
| Peak allocated GPU memory (GiB) | 1.966 ± 0.001 | 1.970 ± 0.001 | +0.004 [+0.004, +0.004] | 80 |
| Peak reserved GPU memory (GiB) | 2.803 ± 0.001 | 2.366 ± 0.001 | -0.437 [-0.437, -0.437] | 80 |

### Fold sensitivity and checkpoint selection

| Fold | Original epoch | Control epoch | Dice difference (pp) | Recall difference (pp) |
|---|---:|---:|---:|---:|
| 0 | 330 | 930 | -0.94 | -1.51 |
| 1 | 510 | 700 | +0.59 | -1.73 |
| 2 | 510 | 520 | -1.00 | -0.19 |
| 3 | 270 | 250 | -2.22 | -2.54 |
| 4 | 740 | 690 | -3.43 | -5.88 |

## Fixed-weight gradient probe

| Gated skip | Original pancreas L2 | Control pancreas L2 | Original shell L2 | Control shell L2 | Original shell/pancreas | Control shell/pancreas | Ratio difference with 95% interval | Patients |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 1.646e-04 | 3.060e-04 | 4.056e-05 | 1.093e-04 | 2.801e-01 | 4.330e-01 | +0.150 [+0.131, +0.170] | 32 |
| 3 | 4.913e-04 | 1.147e-03 | 2.194e-04 | 6.313e-04 | 4.783e-01 | 6.132e-01 | +0.136 [+0.116, +0.156] | 32 |
| 4 | 1.358e-03 | 2.450e-03 | 9.333e-04 | 1.784e-03 | 7.094e-01 | 7.590e-01 | +0.052 [+0.042, +0.063] | 32 |

Arm means use fold–patient entries. 0 arm/skip ratios were undefined due to a zero pancreas gradient. Fold-level gradient effects are included in the paired CSV.

![Paired Dice and gradient ratio effects](paired_effects.png)

## Interpretation and limitations

The control had a higher relative background gradient at gated skip(s) 2, 3, 4. The control had lower held-out Dice and recall. The joint pattern supports a contribution from attenuating the direct skip gradient on this cohort.

The probe describes skip-input gradients at the original validation-selected weights using a tile-wise Dice loss. Training-time changes in those gradients across epochs remain unmeasured. The patient intervals condition on the five fit pairs and one optimization seed. The result applies to the released architecture with NIH Pancreas-CT v2 on this split and training budget.

The run directory contains the scripts, training logs, checkpoint histories, and exact worker commands. Published artifacts contain patient-level summaries.

[Per-case test metrics](per_case.csv) · [Paired estimates](paired_differences.csv) · [Gradient measurements](gradients.csv) · [Reproduction manifest](reproduction.json)
