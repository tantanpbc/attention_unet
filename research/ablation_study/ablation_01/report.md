# Attention U-Net ablation 1 — effect of gating beyond model capacity

## Research question and hypothesis

Does the released multi-gate network improve pancreas segmentation beyond the effect of additional parameters? The primary comparison uses paired per-patient Dice against the capacity-matched ungated model. The same-width ungated arm estimates the effect of adding the gate modules at fixed backbone widths. Higher Dice and recall and lower surface distance with comparable precision against both arms would support the claim. [Research plan](../../attention-unet-research-plan.md) · [Paper Section 3 and Tables 1–3](https://arxiv.org/html/1804.03999v3#S3)

## Methods

The approved five-fold split of NIH Pancreas-CT v2 used 56 training, 8 validation, and 16 test patients per fold. All models trained from scratch for 1,000 epochs and 28 Adam updates per epoch, using the common seed 20261205. Each model used the released four-scale logit fusion, two classes, 2 mm isotropic input, uniform 160 × 160 × 96 crops, stock axial augmentation ranges, batch size 2, and the same TF32 settings. Adam started at 1e-4 with the released 250-epoch half-rate schedule and soft Dice loss. All training arms used the released initialization policy.

Every 10 epochs, label-free full-volume validation inference used 50%-overlapping tiles and averaged logits before argmax. The highest mean validation Dice selected the checkpoint, with ties favoring the earliest epoch. All 15 selected checkpoints were frozen before outer-fold evaluation. Each patient contributes one test result per arm. The capacity-matched control uses the released channel-scaling rule and has 0.112% fewer trainable parameters than the multi-gate arm. [Protocol, patient splits, and selected checkpoint digests](reproduction.json)

## Measured held-out results

Values are patient means ± sample standard deviation. ASSD is the pooled mean symmetric surface-voxel distance on the 2 mm grid. Empty predictions count as zero Dice, recall and precision. Their ASSD is undefined.

| Arm | Trainable parameters | Dice | Recall | Precision | ASSD (mm) | ASSD cases | Empty predictions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Multi-gate | 6,472,784 | 0.7825 ± 0.1073 | 0.7860 ± 0.1515 | 0.8057 ± 0.0827 | 2.299 ± 1.733 | 80 | 0 |
| Same-width U-Net | 5,887,466 | 0.7751 ± 0.1054 | 0.7605 ± 0.1539 | 0.8153 ± 0.0768 | 2.382 ± 1.778 | 80 | 0 |
| Capacity-matched U-Net | 6,465,511 | 0.7811 ± 0.1047 | 0.7769 ± 0.1492 | 0.8091 ± 0.0796 | 2.228 ± 1.675 | 80 | 0 |

Deltas subtract the named control from multi-gate. Brackets show 95% paired percentile bootstrap intervals from 20,000 resamples of patients within their fixed outer folds. Positive overlap deltas and negative ASSD deltas favor gates. ASSD pairs require a defined distance in both arms.

| Control | Dice Δ (pp) | Recall Δ (pp) | Precision Δ (pp) | ASSD Δ (mm) | Valid ASSD pairs | Folds with higher gated Dice |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Capacity-matched U-Net | +0.14 [-0.65, +0.94] | +0.91 [-0.24, +2.09] | -0.34 [-1.24, +0.64] | +0.071 [-0.078, +0.221] | 80 | 3/5 |
| Same-width U-Net | +0.74 [-0.32, +1.86] | +2.55 [+1.08, +4.04] | -0.96 [-1.91, +0.08] | -0.083 [-0.267, +0.084] | 80 | 4/5 |

![Paired Dice by model control with patient bootstrap intervals and fold means](paired_dice.png)

## Measured compute

All held-out timings use RTX A5000 device 0, with one full-volume warm-up per fit. Inference time covers transfer, overlapping forward passes, and reconstruction of the mask. CT loading, normalization, and metric calculation are outside the timed interval. Memory is the PyTorch CUDA allocator measurement.

| Arm | Warm inference (s/case) | Peak inference allocated (GiB) | Peak inference reserved (GiB) | Max training allocated (GiB) |
| --- | ---: | ---: | ---: | ---: |
| Multi-gate | 1.171 ± 0.380 | 1.964 ± 0.000 | 2.801 ± 0.000 | 6.647 |
| Same-width U-Net | 1.159 ± 0.360 | 1.910 ± 0.000 | 2.211 ± 0.000 | 5.836 |
| Capacity-matched U-Net | 1.234 ± 0.472 | 1.827 ± 0.000 | 2.164 ± 0.000 | 6.012 |

![Median training loss and inner validation Dice with interquartile bands across five folds](training_validation.png)

## Protocol details and limitations

The local v2 cohort has 80 cases. The paper's CT-82 and CT-150 splits and the exact original preprocessing artifacts are outside this comparison. The stand-alone runner maps the DICOM SEG to its referenced CT before 2 mm resampling, uses the checked modern transform adapter, and keeps the released gate initialization, which differs from the paper's explicit pass-through description. Full-volume tiling and validation-only checkpointing follow the approved protocol. No edits to the released model definitions were required.

The patient bootstrap intervals are conditional on the trained models and fixed folds. Training sets overlap across folds and each fit uses one initialization seed, so the intervals do not cover all training variability. Fold-specific results provide a sensitivity check. The study prespecified no minimum clinically relevant Dice difference. The measurement concerns parameter count and leaves differences in computation and channel placement inherent to the variants.

## Interpretation

Held-out Dice leaves the benefit beyond added parameters inconclusive on this cohort. The primary mean paired difference is +0.14 [-0.65, +0.94] percentage points and the same-width comparison is +0.74 [-0.32, +1.86] percentage points. Recall, precision, surface distance, and compute are secondary outcomes.

## Result files

- [Per-patient scores](per_case.csv) · [Paired effect estimates](paired_differences.csv)
- [Configurations, splits, and environment](reproduction.json)
