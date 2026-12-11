# Ablation 3 — validation pilot

All six fits used three frozen 14-patient subsets from fold 0. For each draw, the gated model and same-width ungated model trained on the same scans for 28,000 updates. Each model's checkpoint was selected by best mean full-volume Dice on the original eight inner validation patients.

| Subset | Gated validation Dice | Ungated validation Dice | Paired gap (percentage points) |
| --- | ---: | ---: | ---: |
| 1 | 69.29% | 71.16% | -1.88 |
| 2 | 68.78% | 68.63% | +0.14 |
| 3 | 64.46% | 66.78% | -2.32 |

The standard deviation of the three paired gaps was **1.31 percentage points**. The projected subset-selection standard error is **0.76 points for 3 repeats** and **0.59 points for 5 repeats**, against a 0.50-point planning target.

**The planning rule recommends 5 repeats per fold.** Three draws from one fold give a rough estimate. This result uses validation Dice to choose the repeat count. The final comparison will use the original held-out patients after all selected checkpoints are frozen.

[Frozen patient draws](/home/tanht/.cache/attention-unet-runs/Attention-Gated-Netwroks/ablation_03/run_001/subsets.json) · [Pilot settings](/home/tanht/.cache/attention-unet-runs/Attention-Gated-Netwroks/ablation_03/run_001/protocol.json) · [Validation results](/home/tanht/.cache/attention-unet-runs/Attention-Gated-Netwroks/ablation_03/run_001/pilot.json)
