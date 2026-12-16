# ablation-and-benchmark-results

# Attention U-Net ablations and benchmark results

Overlap scores use percentages. Paired overlap changes use percentage points (pp) with 95% confidence intervals (CI). ASSD is average symmetric surface distance in millimeters. Values shown with ± are means and standard deviations. A dash marks an unavailable value.

## Ablation 1. Attention gates and model capacity

Eighty held-out NIH cases. Each paired result subtracts the listed control from Spatial Attention U-Net.

| Model | Trainable parameters | Dice (%) | Recall (%) | Precision (%) | ASSD (mm) | ASSD cases | Empty predictions |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Spatial Attention U-Net | 6,472,784 | 78.25 ± 10.73 | 78.60 ± 15.15 | 80.57 ± 8.27 | 2.299 ± 1.733 | 80 | 0 |
| Same-width 3D U-Net | 5,887,466 | 77.51 ± 10.54 | 76.05 ± 15.39 | 81.53 ± 7.68 | 2.382 ± 1.778 | 80 | 0 |
| Capacity-matched 3D U-Net | 6,465,511 | 78.11 ± 10.47 | 77.69 ± 14.92 | 80.91 ± 7.96 | 2.228 ± 1.675 | 80 | 0 |

| Control | Dice Δ (pp) | Recall Δ (pp) | Precision Δ (pp) | ASSD Δ (mm) | Valid ASSD pairs | Folds favoring Spatial Attention U-Net |
| --- | --- | --- | --- | --- | --- | --- |
| Capacity-matched 3D U-Net | +0.14 [-0.65, +0.94] | +0.91 [-0.24, +2.09] | -0.34 [-1.24, +0.64] | +0.071 [-0.078, +0.221] | 80 | 3/5 |
| Same-width 3D U-Net | +0.74 [-0.32, +1.86] | +2.55 [+1.08, +4.04] | -0.96 [-1.91, +0.08] | -0.083 [-0.267, +0.084] | 80 | 4/5 |

### Compute

| Model | Warm inference (s/case) | Peak inference allocated (GiB) | Peak inference reserved (GiB) | Max training allocated (GiB) |
| --- | --- | --- | --- | --- |
| Spatial Attention U-Net | 1.171 ± 0.380 | 1.964 ± 0.000 | 2.801 ± 0.000 | 6.647 |
| Same-width 3D U-Net | 1.159 ± 0.360 | 1.910 ± 0.000 | 2.211 ± 0.000 | 5.836 |
| Capacity-matched 3D U-Net | 1.234 ± 0.472 | 1.827 ± 0.000 | 2.164 ± 0.000 | 6.012 |

[Study report](ablation_study/ablation_01/report.md) · [Per-patient scores](ablation_study/ablation_01/per_case.csv) · [Paired results](ablation_study/ablation_01/paired_differences.csv) · [Reproduction manifest](ablation_study/ablation_01/reproduction.json)

## Ablation 2. Spatial versus global decoder context

Paired changes subtract Global-gated Attention U-Net from Spatial Attention U-Net. Attention separation is the mean gate response inside the pancreas minus the mean in the nearby background.

| Metric | Spatial Attention U-Net | Global-gated Attention U-Net | Paired change [95% CI] (pp for overlap) | Pairs |
| --- | --- | --- | --- | --- |
| Dice (%) | 78.25 ± 10.73 | 76.26 ± 12.87 | +1.98 [+0.92, +3.16] | 80 |
| Recall (%) | 78.60 ± 15.15 | 76.23 ± 17.16 | +2.38 [+1.04, +3.82] | 80 |
| Precision (%) | 80.57 ± 8.27 | 79.70 ± 8.61 | +0.86 [+0.00, +1.76] | 80 |
| Symmetric mean surface distance (mm) | 2.299 ± 1.733 | 3.167 ± 6.374 | -0.869 [-2.108, -0.112] | 80 |
| Pancreas–background attention separation | 0.1694 ± 0.0341 | 0.0713 ± 0.0149 | +0.0980 [+0.0926, +0.1030] | 80 |

### Fold sensitivity

| Outer fold | Dice change (pp) | Mean attention separation difference |
| --- | --- | --- |
| 0 | +3.30 | +0.0783 |
| 1 | +4.49 | +0.0823 |
| 2 | +3.39 | +0.1201 |
| 3 | -1.67 | +0.1102 |
| 4 | +0.41 | +0.0992 |

### Compute

| Model | Parameters | Inference s/volume | Peak allocated GiB | Peak reserved GiB | Max training allocated GiB |
| --- | --- | --- | --- | --- | --- |
| Spatial Attention U-Net | 6,472,784 | 0.880 ± 0.270 | 1.964 ± 0.000 | 2.801 ± 0.000 | 6.647 |
| Global-gated Attention U-Net | 6,472,784 | 0.878 ± 0.273 | 1.964 ± 0.000 | 2.801 ± 0.000 | 6.647 |

[Study report](ablation_study/ablation_02/report.md) · [Per-patient scores](ablation_study/ablation_02/per_case.csv) · [Paired results](ablation_study/ablation_02/paired_differences.csv) · [Reproduction manifest](ablation_study/ablation_02/reproduction.json)

## Ablation 3. Labeled training set size

Each budget uses the same 80 held-out patients. The 14-scan results average five subset draws per patient. Paired changes subtract Same-width 3D U-Net from Spatial Attention U-Net.

| Training scans | Model | Dice (%) | Recall (%) | Precision (%) | ASSD (mm) | Empty masks |
| --- | --- | --- | --- | --- | --- | --- |
| 14 | Spatial Attention U-Net | 67.25 ± 14.82 | 64.16 ± 18.39 | 75.52 ± 10.65 | 4.381 ± 3.983 | 2/400 |
| 14 | Same-width 3D U-Net | 66.30 ± 14.96 | 61.30 ± 18.21 | 77.40 ± 11.35 | 4.071 ± 3.157 | 1/400 |
| 56 | Spatial Attention U-Net | 78.25 ± 10.73 | 78.60 ± 15.15 | 80.57 ± 8.27 | 2.299 ± 1.733 | 0/80 |
| 56 | Same-width 3D U-Net | 77.51 ± 10.54 | 76.05 ± 15.39 | 81.53 ± 7.68 | 2.382 ± 1.778 | 0/80 |

| Contrast | Dice (pp) | Recall (pp) | Precision (pp) | ASSD (mm) |
| --- | --- | --- | --- | --- |
| 14 scans | +0.95 [+0.21, +1.68] | +2.86 [+1.70, +3.93] | -1.89 [-2.75, -1.00] | +0.364 [+0.011, +0.886] |
| 56 scans | +0.74 [-0.32, +1.86] | +2.55 [+1.08, +4.04] | -0.96 [-1.91, +0.08] | -0.083 [-0.267, +0.084] |
| 14 scans minus 56 scans | +0.21 [-1.06, +1.39] | +0.31 [-1.42, +1.95] | -0.92 [-2.12, +0.19] | +0.447 [+0.070, +0.953] |

### Fold and subset sensitivity

| Outer fold | 14-scan Dice effect (pp) | 56-scan Dice effect (pp) | Change (pp) |
| --- | --- | --- | --- |
| 0 | +0.87 | +0.95 | -0.08 |
| 1 | +0.21 | +1.69 | -1.49 |
| 2 | -0.97 | +1.25 | -2.23 |
| 3 | +3.77 | -0.80 | +4.57 |
| 4 | +0.86 | +0.60 | +0.26 |

The five 14-scan Dice changes by repeat were +3.69, −0.29, +2.38, −0.37, and −0.67 pp.

### Compute

| Scans | Model | Parameters | Warm inference (s/volume) | Peak allocated (GiB) | Peak reserved (GiB) |
| --- | --- | --- | --- | --- | --- |
| 14 | Spatial Attention U-Net | 6,472,784 | 0.936 ± 0.292 | 1.964 ± 0.000 | 2.801 ± 0.000 |
| 14 | Same-width 3D U-Net | 5,887,466 | 0.885 ± 0.270 | 1.910 ± 0.000 | 2.211 ± 0.000 |
| 56 | Spatial Attention U-Net | 6,472,784 | 1.171 ± 0.380 | 1.964 ± 0.000 | 2.801 ± 0.000 |
| 56 | Same-width 3D U-Net | 5,887,466 | 1.159 ± 0.360 | 1.910 ± 0.000 | 2.211 ± 0.000 |

### Validation pilot

| Subset | Spatial Attention U-Net Dice (%) | Same-width 3D U-Net Dice (%) | Paired change (pp) |
| --- | --- | --- | --- |
| 1 | 69.29 | 71.16 | -1.88 |
| 2 | 68.78 | 68.63 | +0.14 |
| 3 | 64.46 | 66.78 | -2.32 |

The three pilot gaps had an SD of 1.31 pp. The estimated standard error was 0.76 pp for three repeats and 0.59 pp for five. [Pilot report](ablation_study/ablation_03/pilot.md)

[Study report](ablation_study/ablation_03/report.md) · [Per-patient scores](ablation_study/ablation_03/per_case.csv) · [Paired results](ablation_study/ablation_03/paired_differences.csv) · [Reproduction manifest](ablation_study/ablation_03/reproduction.json)

## Ablation 4. Direct skip gradient

Unit-gradient Attention U-Net sets the direct skip-gradient multiplier to one. Paired changes subtract Spatial Attention U-Net from Unit-gradient Attention U-Net.

| Metric | Spatial Attention U-Net | Unit-gradient Attention U-Net | Paired change [95% CI] (pp for overlap) | Pairs |
| --- | --- | --- | --- | --- |
| Dice (%) | 78.25 ± 10.73 | 76.85 ± 11.77 | -1.40 [-2.54, -0.26] | 80 |
| Recall (%) | 78.60 ± 15.15 | 76.23 ± 15.98 | -2.37 [-3.93, -0.81] | 80 |
| Precision (%) | 80.57 ± 8.27 | 80.68 ± 8.88 | +0.11 [-0.67, +0.88] | 80 |
| ASSD (mm) | 2.299 ± 1.733 | 2.533 ± 3.070 | +0.234 [-0.139, +0.751] | 80 |
| Inference (s / patient) | 0.882 ± 0.270 | 0.877 ± 0.280 | -0.006 [-0.011, -0.000] | 80 |
| Peak allocated GPU memory (GiB) | 1.966 ± 0.001 | 1.970 ± 0.001 | +0.004 [+0.004, +0.004] | 80 |
| Peak reserved GPU memory (GiB) | 2.803 ± 0.001 | 2.366 ± 0.001 | -0.437 [-0.437, -0.437] | 80 |

### Fold sensitivity and selected epochs

| Fold | Spatial Attention U-Net epoch | Unit-gradient Attention U-Net epoch | Dice difference (pp) | Recall difference (pp) |
| --- | --- | --- | --- | --- |
| 0 | 330 | 930 | -0.94 | -1.51 |
| 1 | 510 | 700 | +0.59 | -1.73 |
| 2 | 510 | 520 | -1.00 | -0.19 |
| 3 | 270 | 250 | -2.22 | -2.54 |
| 4 | 740 | 690 | -3.43 | -5.88 |

### Fixed-weight gradient probe

Paired changes compare the shell-to-pancreas gradient ratio on the same inner-validation cases.

| Gated skip | Spatial Attention U-NetPancreas L2 | Unit-gradient Attention U-NetPancreas L2 | Spatial Attention U-NetShell L2 | Unit-gradient Attention U-NetShell L2 | Spatial Attention U-NetShell/pancreas | Unit-gradient Attention U-NetShell/pancreas | Ratio difference with 95% interval | Patients |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2 | 1.646e-04 | 3.060e-04 | 4.056e-05 | 1.093e-04 | 2.801e-01 | 4.330e-01 | +0.150 [+0.131, +0.170] | 32 |
| 3 | 4.913e-04 | 1.147e-03 | 2.194e-04 | 6.313e-04 | 4.783e-01 | 6.132e-01 | +0.136 [+0.116, +0.156] | 32 |
| 4 | 1.358e-03 | 2.450e-03 | 9.333e-04 | 1.784e-03 | 7.094e-01 | 7.590e-01 | +0.052 [+0.042, +0.063] | 32 |

[Per-case gradient measurements](ablation_study/ablation_04/gradients.csv)

[Study report](ablation_study/ablation_04/report.md) · [Per-patient scores](ablation_study/ablation_04/per_case.csv) · [Paired results](ablation_study/ablation_04/paired_differences.csv) · [Reproduction manifest](ablation_study/ablation_04/reproduction.json)

## Ablation 5. Sigmoid and spatial softmax

Spatial Attention U-Net is the sigmoid reference. The gain-matched variant starts with the same mean gate strength.

### Convergence

| Model | Mean validation Dice through epoch 250 (%) |
| --- | --- |
| Spatial Attention U-Net | 64.57 ± 10.24 |
| Raw-softmax Attention U-Net | 61.35 ± 9.85 |
| Gain-matched softmax Attention U-Net | 62.43 ± 10.15 |

| Comparison | Early validation Dice (pp, 95% CI) | Held-out Dice (pp, 95% CI) |
| --- | --- | --- |
| Spatial Attention U-Net − Raw-softmax Attention U-Net | +3.19 [+1.54, +4.78] | +0.16 [-0.93, +1.23] |
| Spatial Attention U-Net − Gain-matched softmax Attention U-Net | +2.09 [+0.93, +3.24] | +1.46 [+0.47, +2.57] |
| Gain-matched softmax Attention U-Net − Raw-softmax Attention U-Net | +1.11 [-0.70, +2.74] | -1.31 [-2.55, -0.20] |

### Held-out performance

| Metric | Spatial Attention U-Net | Raw-softmax Attention U-Net | Gain-matched softmax Attention U-Net |
| --- | --- | --- | --- |
| Dice (%) | 78.25 ± 10.73 | 78.09 ± 9.42 | 76.79 ± 11.30 |
| Recall (%) | 78.60 ± 15.15 | 78.81 ± 13.79 | 76.02 ± 15.79 |
| Precision (%) | 80.57 ± 8.27 | 79.34 ± 8.91 | 80.21 ± 8.44 |
| ASSD (mm) | 2.299 ± 1.733 | 2.320 ± 1.473 | 2.456 ± 1.537 |
| Inference (s per scan) | 0.948 ± 0.285 | 0.941 ± 0.305 | 0.971 ± 0.340 |
| Peak allocated GPU memory (GiB) | 1.969 ± 0.003 | 1.971 ± 0.003 | 1.970 ± 0.003 |
| Peak reserved GPU memory (GiB) | 2.806 ± 0.003 | 2.808 ± 0.003 | 2.807 ± 0.004 |

| Fold | Spatial Attention U-Net epoch | Raw-softmax Attention U-Net epoch | Gain-matched softmax Attention U-Net epoch | Dice change vs. Raw-softmax Attention U-Net (pp) | Dice change vs. Gain-matched softmax Attention U-Net (pp) |
| --- | --- | --- | --- | --- | --- |
| 0 | 330 | 950 | 830 | +0.45 | +2.12 |
| 1 | 510 | 880 | 510 | +0.34 | +3.23 |
| 2 | 510 | 360 | 790 | +2.16 | +1.12 |
| 3 | 270 | 810 | 440 | -2.61 | -0.54 |
| 4 | 740 | 690 | 940 | +0.44 | +1.39 |

Empty predictions were zero in all three arms.

### Gate diagnostics

Effective support is the fraction of the grid used by the gate. Lower values indicate more concentrated gates.

| Stage | Model | Mean mask | Effective support | Projection gradient L2 |
| --- | --- | --- | --- | --- |
| Initial | Spatial Attention U-Net | 5.342e-01 | 0.797 | 3.274e-01 |
| Initial | Raw-softmax Attention U-Net | 6.337e-04 | 0.401 | 6.450e-04 |
| Initial | Gain-matched softmax Attention U-Net | 5.312e-01 | 0.088 | 2.910e-01 |
| Selected | Spatial Attention U-Net | 7.475e-02 | 0.194 | 7.563e-02 |
| Selected | Raw-softmax Attention U-Net | 6.337e-04 | 0.011 | 7.840e-02 |
| Selected | Gain-matched softmax Attention U-Net | 5.312e-01 | 0.036 | 6.540e-02 |

[Validation curves](ablation_study/ablation_05/validation_curve.csv) · [Gate diagnostics by case](ablation_study/ablation_05/gate_diagnostics.csv)

[Study report](ablation_study/ablation_05/report.md) · [Per-patient scores](ablation_study/ablation_05/per_case.csv) · [Paired results](ablation_study/ablation_05/paired_differences.csv) · [Reproduction manifest](ablation_study/ablation_05/reproduction.json)

## Extended ablations

### NIH architecture build-up

Stages B–D use the same 80 held-out NIH cases. The newer Stage A summary was supplied in chat. Its patient count, fold assignments, and per-patient scores are unverified. A → B is a difference of reported means.

| Stage | Architecture change | Dice (%) | Recall (%) | Precision (%) | ASSD (mm) | Dice change (pp) [paired 95% CI] |
| --- | --- | --- | --- | --- | --- | --- |
| A · Single-head 3D U-Net | Predict from the finest decoder stage | 75.01 | 75.10 | 74.92 | 3.62 | — |
| B · Same-width 3D U-Net | Fuse predictions from four decoder stages | 77.51 | 76.05 | 81.53 | 2.38 | +2.50 (difference of means) |
| C · Global-gated Attention U-Net | Add attention gates with global decoder context | 76.26 | 76.23 | 79.70 | 3.17 | −1.24 [−2.56, −0.08] |
| D · Spatial Attention U-Net | Use spatial decoder context in the existing gates | 78.25 | 78.60 | 80.57 | 2.30 | +1.98 [+0.92, +3.16] |

Spatial Attention U-Net minus Same-width 3D U-Net was **+0.74 pp [−0.32, +1.86]**. The difference of reported means between Spatial Attention U-Net and the newer Single-head 3D U-Net was **+3.24 pp**. [Paired NIH results](ablation_study/nih_module_addition/report.md) · [Earlier single-head run](ablation_study/nih_module_addition/single-head-results.md)

### Decoder context across cohorts

| Cohort | Paired patients | Global-gated Attention U-Net Dice (%) | Spatial Attention U-Net Dice (%) | Spatial minus global (pp) [95% CI] |
| --- | --- | --- | --- | --- |
| NIH CT pancreas | 80 | 76.26 | 78.25 | +1.98 [+0.92, +3.16] |
| Corrected WORD CT pancreas | 30 | 48.18 | 43.59 | −4.59 [−8.51, −0.95] |
| AMOS22-MRI pancreas | 60 | 75.24 | 76.17 | +0.93 [−0.38, +2.34] |
| AMOS22-MRI liver | 60 | 95.21 | 95.01 | −0.20 [−0.49, +0.05] |
| AMOS22-MRI spleen | 59 | 93.27 | 93.33 | +0.06 [−0.79, +0.96] |

WORD used frozen NIH ensembles. The MRI arms used the same split and training recipe on different accelerators and PyTorch versions. [WORD report and per-case scores](ablation_study/word_external_ablation/report.md) · [AMOS22-MRI report and per-case scores](ablation_study/amos_mri_spatial_context/report.md)

### AMOS22-MRI organ metrics

| Organ | Model | Dice (%) | Recall (%) | Precision (%) | ASSD (mm) |
| --- | --- | --- | --- | --- | --- |
| pancreas | Global-gated Attention U-Net | 75.24 | 73.35 | 80.90 | 3.10 |
| pancreas | Spatial Attention U-Net | 76.17 | 75.92 | 79.23 | 3.02 |
| liver | Global-gated Attention U-Net | 95.21 | 95.06 | 95.63 | 1.88 |
| liver | Spatial Attention U-Net | 95.01 | 95.14 | 95.26 | 1.87 |
| spleen | Global-gated Attention U-Net | 93.27 | 92.26 | 95.03 | 1.49 |
| spleen | Spatial Attention U-Net | 93.33 | 92.62 | 94.72 | 1.74 |

## Benchmark results

### Pancreas metrics by cohort

Each table is sorted by Dice from lowest to highest. Bold highlights the highest Dice, recall, and precision and the lowest ASSD and empty-mask count, including ties. Bold model names mark proposed improvements to Attention U-Net. ASSD case counts include patients with defined distances.

#### NIH CT

| Model | Patients | Dice (%) | Recall (%) | Precision (%) | ASSD (mm) | ASSD cases | Empty masks |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Swin UNETR | 80 | 76.19 | 76.04 | 77.89 | 2.67 | 80 | **0** |
| Global-gated Attention U-Net | 80 | 76.26 | 76.23 | 79.70 | 3.17 | 80 | **0** |
| 3D U-Net | 80 | 77.51 | 76.05 | 81.53 | 2.38 | 80 | **0** |
| **Focal Tversky Attention U-Net** | 80 | 77.93 | **82.13** | 76.32 | 2.58 | 80 | **0** |
| **Hybrid Attention U-Net** | 80 | 77.94 | 77.31 | 81.10 | 2.31 | 80 | **0** |
| Spatial Attention U-Net | 80 | 78.25 | 78.60 | 80.57 | 2.30 | 80 | **0** |
| MedNeXt v1-S | 80 | 78.74 | 77.86 | **81.68** | 2.17 | 80 | **0** |
| **`retina_unet`** | 80 | **79.42** | 79.90 | 80.10 | **2.11** | 80 | **0** |

#### AMOS22-MRI

| Model | Patients | Dice (%) | Recall (%) | Precision (%) | ASSD (mm) | ASSD cases | Empty masks |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Swin UNETR | 60 | 74.07 | 74.50 | 75.53 | 3.93 | 60 | **0** |
| 3D U-Net | 60 | 74.32 | 72.95 | 79.49 | 3.65 | 60 | **0** |
| Global-gated Attention U-Net | 60 | 75.24 | 73.35 | **80.90** | 3.10 | 60 | **0** |
| Spatial Attention U-Net | 60 | 76.17 | 75.92 | 79.23 | 3.02 | 60 | **0** |
| MedNeXt v1-S | 60 | 76.24 | 77.02 | 77.71 | **2.97** | 60 | **0** |
| **`retina_unet`** | 60 | **76.56** | **77.03** | 77.44 | 2.99 | 60 | **0** |

#### WORD CT (orientation corrected)

| Model | Patients | Dice (%) | Recall (%) | Precision (%) | ASSD (mm) | ASSD cases | Empty masks |  |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Swin UNETR | 30 | 39.10 | 31.94 | 65.58 | 19.79 | 30 | **0** |  |
| 3D U-Net | 30 | 40.11 | 31.02 | 78.98 | 11.37 | 26 | 4 |  |
| Spatial Attention U-Net | 30 | 43.59 | 34.02 | 81.71 | 12.08 | 28 | 2 |  |
| **IB Attention U-Ne** | 30 | 45.95 | 35.06 | 85.57 | 9.64 | 29 | 1 |  |
| Global-gated Attention U-Net | 30 | 48.18 | 36.88 | 86.13 | 8.58 | 29 | 1 |  |
| MedNeXt v1-S | 30 | 52.51 | 43.50 | 71.81 | 10.57 | 30 | **0** |  |
| **Hybrid Attention U-Net** | 30 | 53.24 | 41.92 | **87.06** | **6.46** | 30 | **0** |  |
| **Focal Tversky Attention U-Net** | 30 | **55.52** | **45.78** | 83.98 | 6.65 | 29 | 1 |  |