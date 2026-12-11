# Ablation 5 · Sigmoid versus spatial softmax

Does sigmoid improve training convergence and final pancreas segmentation once spatial softmax starts at the same mean gate strength? The three arms are the released sigmoid model, raw softmax, and gain-matched softmax. [Research plan](../../attention-unet-research-plan.md#ablation-5-execution-sequence) · [Attention U-Net, Section 2](https://arxiv.org/html/1804.03999v3#S2)

## Methods

- The five sigmoid references and their training histories come from ablation 1. The ten new fits reuse the same 56/8/16 patient folds, seed 20261205, 2 mm inputs, 160×160×96 crops, augmentations, batch size 2, released initialization, Adam, fused Dice loss, TF32, and 1,000 epochs (28,000 optimizer updates).
- Both softmax arms use the released spatial-softmax branch at all six heads, with the same projections, trilinear interpolation, skip output transforms, and four-scale prediction fusion. All arms have **6,472,784 trainable parameters**.
- The gain-matched mask is spatial softmax times the coarse-grid size times the corresponding initial sigmoid mean. Each fold and head's fixed mean is calculated on all 56 seeded epoch-one training crops using the original batch statistics. Training starts from a fresh initialization.
- Mean Dice at the 25 validation checks through epoch 250 measures early convergence. All validation and test scans use 50%-overlapping full-volume tiles with averaged logits. The maximum mean validation Dice over all 100 checks selects each checkpoint, with ties going to the earliest epoch.
- Held-out scoring starts after all 15 checkpoints are frozen and uses A5000 GPU 1 with one full-volume warm-up per fit. Intervals use 20,000 paired patient bootstrap resamples within test folds. Validation patients appearing in multiple folds are averaged by patient before resampling.

## Convergence

| Variant | Mean first-250 validation Dice |
|---|---:|
| Sigmoid | 0.6457 ± 0.1024 |
| Raw softmax | 0.6135 ± 0.0985 |
| Gain-matched softmax | 0.6243 ± 0.1015 |

Values are mean ± SD across validation fold–patient entries. The differences below use paired patient intervals.

| Comparison | Early validation Dice (pp, 95% CI) | Held-out Dice (pp, 95% CI) |
|---|---:|---:|
| Sigmoid − Raw softmax | +3.19 [+1.54, +4.78] | +0.16 [-0.93, +1.23] |
| Sigmoid − Gain-matched softmax | +2.09 [+0.93, +3.24] | +1.46 [+0.47, +2.57] |
| Gain-matched softmax − Raw softmax | +1.11 [-0.70, +2.74] | -1.31 [-2.55, -0.20] |

![Validation Dice over updates and paired held-out Dice effects](convergence_and_dice.png)

## Held-out performance

| Metric | Sigmoid | Raw softmax | Gain-matched softmax |
|---|---:|---:|---:|
| Dice | 0.7825 ± 0.1073 | 0.7809 ± 0.0942 | 0.7679 ± 0.1130 |
| Recall | 0.7860 ± 0.1515 | 0.7881 ± 0.1379 | 0.7602 ± 0.1579 |
| Precision | 0.8057 ± 0.0827 | 0.7934 ± 0.0891 | 0.8021 ± 0.0844 |
| ASSD (mm) | 2.299 ± 1.733 | 2.320 ± 1.473 | 2.456 ± 1.537 |
| Inference (s per scan) | 0.948 ± 0.285 | 0.941 ± 0.305 | 0.971 ± 0.340 |
| Peak allocated GPU memory (GiB) | 1.969 ± 0.003 | 1.971 ± 0.003 | 1.970 ± 0.003 |
| Peak reserved GPU memory (GiB) | 2.806 ± 0.003 | 2.808 ± 0.003 | 2.807 ± 0.004 |

Values are patient mean ± SD. Undefined ASSD counts from empty predictions were Sigmoid 0, Raw softmax 0, Gain-matched softmax 0. The paired CSV includes the secondary endpoints and the number of available pairs.

| Fold | Selected epochs (sigmoid / raw / matched) | Sigmoid − raw Dice (pp) | Sigmoid − matched Dice (pp) |
|---|---|---:|---:|
| 0 | 330 / 950 / 830 | +0.45 | +2.12 |
| 1 | 510 / 880 / 510 | +0.34 | +3.23 |
| 2 | 510 / 360 / 790 | +2.16 | +1.12 |
| 3 | 270 / 810 / 440 | -2.61 | -0.54 |
| 4 | 740 / 690 / 940 | +0.44 | +1.39 |

## Gate behavior

All six heads are measured on 40 matched validation fold–patient entries at initialization and at the validation-selected checkpoints. Effective support is 1 divided by the coarse-grid size times the sum of squared unit-mass mask coefficients. Smaller values indicate higher concentration. Gradient norms combine the fused Dice-loss gradients for the three logit projections and their biases within each head. Per-case values average across tiles. The CSV provides the head-level values and maximum mask coefficients.

| Stage | Variant | Mean mask | Effective support | Projection gradient L2 |
|---|---|---:|---:|---:|
| Initial | Sigmoid | 5.342e-01 | 0.797 | 3.274e-01 |
| Initial | Raw softmax | 6.337e-04 | 0.401 | 6.450e-04 |
| Initial | Gain-matched softmax | 5.312e-01 | 0.088 | 2.910e-01 |
| Selected | Sigmoid | 7.475e-02 | 0.194 | 7.563e-02 |
| Selected | Raw softmax | 6.337e-04 | 0.011 | 7.840e-02 |
| Selected | Gain-matched softmax | 5.312e-01 | 0.036 | 6.540e-02 |

## Interpretation and limitations

Sigmoid retained a early validation Dice advantage after gain matching. Sigmoid retained a held-out Dice advantage after gain matching.

The gain-matched control matches only the starting mean. Its coefficients can exceed 1, and the fixed scale changes the magnitude of its softmax gradients. Convergence is measured through validation segmentation performance, with parameter-gradient measurements at two training stages. Uncertainty is conditional on the fixed folds, one optimization seed, and the NIH Pancreas-CT v2 cohort.

[Held-out cases](per_case.csv) · [Paired estimates](paired_differences.csv) · [Validation histories](validation_curve.csv) · [Gate diagnostics](gate_diagnostics.csv) · [Reproduction manifest](reproduction.json)
