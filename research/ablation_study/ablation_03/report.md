# Attention U-Net ablation 3 — training with fewer labeled scans

Does the Dice advantage of attention gates persist with fewer labeled training scans? The comparison uses the released Attention U-Net and the same-width ungated U-Net. The 56-scan reference comes from ablation 1. [Research plan](../../attention-unet-research-plan.md#ablation-3-execution-sequence) · [Paper, Section 3 and Table 1](https://arxiv.org/pdf/1804.03999#page=7)

## Methods

Both arms used the same 14-patient training subset for each seeded draw from the original 56 training cases. Five draws per fold yielded 50 trained fits. The six validation-pilot fits count toward that total. Each fold retained eight validation and 16 test patients. All fits used the same preprocessing, augmentation, model settings, fused Dice loss, Adam, TF32, and batch size 2 as ablation 1. Each fit used 28,000 optimizer updates. The learning rate halved every 7,000 updates, and the best mean full-volume validation Dice checked every 280 updates selected the checkpoint, with ties going to the earliest check. The 50 selected checkpoints were frozen before held-out inference. [Validation pilot](pilot.md) · [Settings and splits](reproduction.json)

## Measured held-out results

Rows summarize 80 unique patients per arm. The 14-scan arm values average repeated results within each patient. Empty masks count as zero for overlap metrics. Surface distance is undefined for empty masks and averages available observations. Each paired surface comparison requires a distance in both arms.

| Training scans | Arm | Dice | Recall | Precision | ASSD (mm) | Empty masks |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 14 | Attention U-Net | 0.6725 ± 0.1482 | 0.6416 ± 0.1839 | 0.7552 ± 0.1065 | 4.381 ± 3.983 | 2/400 |
| 14 | Same-width U-Net | 0.6630 ± 0.1496 | 0.6130 ± 0.1821 | 0.7740 ± 0.1135 | 4.071 ± 3.157 | 1/400 |
| 56 | Attention U-Net | 0.7825 ± 0.1073 | 0.7860 ± 0.1515 | 0.8057 ± 0.0827 | 2.299 ± 1.733 | 0/80 |
| 56 | Same-width U-Net | 0.7751 ± 0.1054 | 0.7605 ± 0.1539 | 0.8153 ± 0.0768 | 2.382 ± 1.778 | 0/80 |

Arm values are means ± patient-level sample standard deviations. Below, positive overlap differences favor the gated model and negative distance differences favor the gated model. The change is the 14-scan gate effect minus the 56-scan gate effect, paired on the same patients. Intervals use 20,000 patient bootstrap resamples stratified by the original outer folds.

| Contrast | Dice (pp) | Recall (pp) | Precision (pp) | ASSD (mm) |
| --- | ---: | ---: | ---: | ---: |
| 14 scans | +0.95 [+0.21, +1.68] | +2.86 [+1.70, +3.93] | -1.89 [-2.75, -1.00] | +0.364 [+0.011, +0.886] |
| 56 scans | +0.74 [-0.32, +1.86] | +2.55 [+1.08, +4.04] | -0.96 [-1.91, +0.08] | -0.083 [-0.267, +0.084] |
| 14 scans minus 56 scans | +0.21 [-1.06, +1.39] | +0.31 [-1.42, +1.95] | -0.92 [-2.12, +0.19] | +0.447 [+0.070, +0.953] |

![Paired Dice effects and confidence intervals, with individual repeats at 14 scans](paired_dice.png)

The five individual repeat Dice effects at 14 scans were +3.69, -0.29, +2.38, -0.37, -0.67 percentage points.

| Outer fold | 14-scan Dice effect (pp) | 56-scan Dice effect (pp) | Change (pp) |
| ---: | ---: | ---: | ---: |
| 0 | +0.87 | +0.95 | -0.08 |
| 1 | +0.21 | +1.69 | -1.49 |
| 2 | -0.97 | +1.25 | -2.23 |
| 3 | +3.77 | -0.80 | +4.57 |
| 4 | +0.86 | +0.60 | +0.26 |

## Compute

The 14-scan evaluations used A5000 GPU 6 with warm-up per checkpoint. The 56-scan values come from the earlier A5000 run. Memory is the PyTorch CUDA allocator measurement.

| Scans | Arm | Parameters | Warm inference (s/volume) | Peak allocated (GiB) | Peak reserved (GiB) |
| ---: | --- | ---: | ---: | ---: | ---: |
| 14 | Attention U-Net | 6,472,784 | 0.936 ± 0.292 | 1.964 ± 0.000 | 2.801 ± 0.000 |
| 14 | Same-width U-Net | 5,887,466 | 0.885 ± 0.270 | 1.910 ± 0.000 | 2.211 ± 0.000 |
| 56 | Attention U-Net | 6,472,784 | 1.171 ± 0.380 | 1.964 ± 0.000 | 2.801 ± 0.000 |
| 56 | Same-width U-Net | 5,887,466 | 1.159 ± 0.360 | 1.910 ± 0.000 | 2.211 ± 0.000 |

## Interpretation and limitations

The Dice results support a gate advantage with 14 labeled scans. The full-data Dice advantage remains uncertain. The interval for the change in gate effect between budgets includes zero.

The 80 test patients and their fold assignments are shared across budgets. The intervals reflect patient resampling conditional on the fitted subsets and one training seed. The repeat and fold estimates show sensitivity to the labeled training draws. The same optimizer budget exposes the smaller training set to more passes per labeled scan. This study uses a single binary segmentation cohort.

## Result files

- [Per-case scores](per_case.csv) · [Paired effects and fold estimates](paired_differences.csv)
- [Pilot, approval, protocol, and checkpoint provenance](reproduction.json)
