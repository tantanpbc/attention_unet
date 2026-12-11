# Attention U-Net research plan

**Status** — Ablations 1–5 are complete. Phase 2 (more datasets and baseline models) is scoped in [Phase 2](#phase-2-additional-datasets-and-baseline-models) and has not started.

## Executive summary

The first phase asks two questions. Do learned gates improve pancreas segmentation beyond what extra U-Net capacity provides? Does the spatial decoder signal explain part of that gain? Both comparisons share one Attention U-Net reference and require four model variants in total.

This checkout is the authors’ official implementation of **Oktay et al., *Attention U-Net: Learning Where to Look for the Pancreas*, MIDL 2018**, at commit `eee4881`. The released 3D CT model uses two additive sigmoid gates at each of three skip levels, leaves the finest skip ungated, and fuses predictions from four decoder scales. Sections 1.2 and 2 propose that spatially varying decoder context helps the gates suppress irrelevant encoder features. [Original paper](https://arxiv.org/html/1804.03999v3) · [Repository README](../README.md) · [3D model](../models/networks/unet_CT_multi_att_dsv_3D.py)

The paper’s strongest result came from **CT-150**. With 120 training scans, pancreas Dice rose from **0.814 to 0.840** and recall from **0.806 to 0.841**. The similarly sized widened U-Net reached **0.821 Dice**. On **CT-82 trained from scratch**, Dice rose from **0.815 to 0.821**, and mean surface distance fell from **2.576 to 2.333 mm**. The paper reports *p* = 0.03 for surface distance and *p* = 0.09 for recall on that split. Plan around a potentially small effect on the public cohort. [Paper, Tables 1–3](https://arxiv.org/pdf/1804.03999#page=7)

## Shared evaluation protocol

- **Data and scope.** Use the local **80-case NIH Pancreas-CT v2** release for binary pancreas segmentation from scratch. After approval, verify CT–mask geometry, match by patient and referenced series, and resample to the paper’s 2 mm isotropic spacing. Use five fixed patient-level folds with a separate validation subset inside each training fold. This evaluates the architecture on v2. Exact CT-82 split reproduction, CT-150 transfer, and multi-organ gate specialization are outside this cohort’s scope. [Local data](../data/Pancreas-CT-v2/) · [TCIA version history](https://wiki.cancerimagingarchive.net/display/public/pancreas-ct#PancreasCT-Versions) · [Paper, Section 3](https://arxiv.org/html/1804.03999v3#S3)
- **Training controls.** Use two output classes and the paper’s **Adam and Dice-loss** recipe. Hold preprocessing, input coverage, augmentation, effective batch size, optimizer updates, initialization policy, and checkpoint selection constant across arms. Use label-free full-volume inference and reserve outer test folds for final scoring. The released config expects four classes, the options loader leaves the trainer on SGD, and the stock loop evaluates test data each epoch. Retain the released gate initializer across gated arms and document that it lacks the paper’s explicit pass-through initialization. [CT config](../configs/config_unet_ct_multi_att_dsv.json) · [Options loader](../models/__init__.py) · [Optimizer](../models/utils.py) · [Training loop](../train_segmentation.py) · [Gate initialization](../models/layers/grid_attention_layer.py)
- **Readout.** Use **paired per-patient Dice** as the primary endpoint. Report recall, precision, symmetric mean surface distance in mm, parameters, warmed inference time, and peak GPU memory. Report paired patient-level confidence intervals and fold or seed sensitivity. Treat an interval compatible with both a worthwhile gain and a loss as inconclusive.
- **GPU scheduling after ablation 3.** Limit this project's training and scoring to **four GPUs total** across all active runs. Use one idle A5000 per GPU worker and count this project's active workers before launching another. Queue jobs above the cap so the other four GPUs are available to other users.

## 1. Ranked ablation plan

The ranking puts the paper’s main empirical claim first, then its defining architectural choice, then supporting claims about data efficiency, gradients, and convergence. **Ranks 1–2 are essential.** Ranks 3–5 are secondary. Each comparison uses the shared evaluation protocol above.

| Rank | Claim or design choice | Exact comparison and controls | What would support or weaken the claim |
|---|---|---|---|
| **1 · Essential** | **Gates improve segmentation beyond added capacity.** [Section 3, Tables 1–3](https://arxiv.org/pdf/1804.03999#page=7) | Compare the released multi-gate model with **(a)** the official ungated CT U-Net at the same widths and **(b)** an ungated U-Net widened as uniformly as possible to match the gated model’s parameter count. Pick widths using parameter counts before seeing outcomes. Keep the four-scale prediction fusion and training protocol in all arms. [Ungated model](../models/networks/unet_CT_dsv_3D.py) | Higher paired Dice and recall, with comparable precision and lower surface error, against both controls support the claim. If widening closes the gap, the gain over the same-width U-Net is consistent with a capacity explanation. Measure the overhead on the same hardware. |
| **2 · Essential** | **Spatial grid conditioning adds value over a global decoder vector.** [Sections 1.2 and 2, Figure 2](https://arxiv.org/html/1804.03999v3#S2) | At each gate, spatially average the existing decoder tensor `g` and broadcast it before the same projection. Keep the local encoder input, both gate branches, sigmoid, interpolation, fusion, and parameters identical. The global control can still produce a spatial mask through the encoder input. | Better Dice or recall and stronger pancreas-versus-nearby-background mask separation support the grid mechanism. Similar results with tight intervals weaken the case for spatial decoder conditioning. The paper describes the expected advantage without a tabulated grid-versus-global result. |
| **3 · Secondary** | **The gain persists with fewer labeled scans.** [Section 3, Table 1](https://arxiv.org/pdf/1804.03999#page=7) | Reuse the full-data gated and same-width ungated arms. Retrain both on the same repeated, nested subsets of about **25%** of the training patients. Hold validation patients, test patients, and optimizer updates fixed. | A positive gate effect at both data budgets supports persistence. Report the difference between the two effects with uncertainty. The paper’s Dice gain was **0.026 at both CT-150 budgets**, so a larger gain in the low-data regime is a separate hypothesis. |
| **4 · Secondary** | **Down-weighting direct skip gradients helps suppress background updates.** [Section 2, Eq. 3 and Figure 3](https://arxiv.org/pdf/1804.03999#page=5) | Compare the original `αx` with `x + (α−1)·stopgrad(x)`. The forward mask and the gradient through `α` are preserved, while the direct gradient multiplier changes from `α` to `1`. Compare per-voxel gradient norms on the gated skip in pancreas and nearby background. | More relative background gradient and worse held-out recall or Dice in the control support a training benefit from this gradient route. A gradient change with stable segmentation supports the mechanism’s immediate effect while leaving its performance contribution uncertain. |
| **5 · Secondary** | **Sigmoid improves gate convergence relative to spatial softmax.** [Section 2, Eq. 2](https://arxiv.org/html/1804.03999v3#S2) | Change only the per-head mask normalizer on the coarse grid. Compare raw spatial softmax and a sensitivity variant scaled to match sigmoid’s initial mean gain. Keep logits, interpolation, schedule, and output transforms fixed. The repo already has a raw spatial-softmax path. [Gate implementation](../models/layers/grid_attention_layer.py) | Faster validation convergence and better final Dice after accounting for gain support the choice of sigmoid. If the difference disappears after gain matching, the raw comparison mainly reflects activation scale. Record mask concentration and gate gradient norms. |

## 2. Ranked model improvement options

Each ranking is independent, with **1** meaning newest, most novel, strongest evidence, or highest overall priority. **Novelty** measures distance from the original architecture and how established the change is. **Evidence** favors matched-backbone comparisons on pancreas CT and accounts for dimensionality and cohort differences. **Overall priority** weighs evidence, relevance to the gate study, and implementation and evaluation effort. The results below were reported in the cited studies. Transfer to this checkout remains to be measured.

| Overall | Option and verified source | Recency | Novelty | Evidence | Proposed change, evidence, and trade-offs |
|---|---|---:|---:|---:|---|
| **1** | **Hybrid spatial and channel gating.** Yingjing Yan and Defu Zhang, *Multi-scale U-like Network with Attention Mechanism for Automatic Pancreas Segmentation*, **PLOS ONE**, May 2021. [DOI and Table 3](https://doi.org/10.1371/journal.pone.0252287) | 3 | 3 | 1 | Keep the original 3D spatial gate and decoder context, then add pooled channel weights at the same skips. In the authors’ **2.5D** NIH pancreas CT comparison, their hybrid gate raised Dice from **83.10% to 86.61%** against Oktay’s gate on the same backbone. Their gate also changes spatial fusion, so the reported gain cannot be attributed to channel weighting alone. **Medium effort.** Test the channel branch alone and measure parameter, memory, and latency changes. |
| **2** | **Focal Tversky loss.** Nabila Abraham and Naimul Mefraz Khan, *A Novel Focal Tversky Loss Function With Improved Attention U-Net for Lesion Segmentation*, **IEEE ISBI**, 2019. [DOI](https://doi.org/10.1109/ISBI.2019.8759329) · [Results and loss setup](https://arxiv.org/html/1810.07842#S3) | 4 | 4 | 4 | Keep the original architecture and compare Dice, plain Tversky, and focal Tversky on the fused output. On the paper’s multi-input Attention U-Net, its focal-Tversky training recipe increased Dice from **0.716 to 0.804** on BUS 2017 breast ultrasound and **0.827 to 0.856** on ISIC 2018 dermoscopy. **Indirect evidence:** both are 2D lesion tasks, and the authors used different losses for intermediate and final outputs. **Low effort.** Pin the loss convention and tune on validation data. A recall gain may come with lower precision. |
| **3** | **Cross-attention at coarse skips.** Olivier Petit, Nicolas Thome, Clément Rambour, Loïc Themyr, Toby Collins, and Luc Soler, *U-Net Transformer: Self and Cross Attention for Medical Image Segmentation*, **MLMI workshop proceedings**, September 2021. [DOI](https://doi.org/10.1007/978-3-030-87589-3_28) · [Table 1](https://www.olivier-petit.fr/documents/U_Transformer_MLMI_2021_final.pdf#page=6) | 2 | 2 | 2 | Replace a coarse skip gate with query–key–value cross-attention before testing any bottleneck self-attention. On legacy NIH Pancreas-CT, with the same **2D** convolutional backbone, Dice was **76.82%** for Attention U-Net, **77.84%** with cross-attention alone, and **78.50%** with both attention modules. **High effort.** Volumetric token count can make the operation expensive. Pooling or windowing would change how much long-range context the port can use. |
| **4** | **Uncertainty-guided implicit boundary refinement.** Chaohui Zhang and Anusha Achuthan, *IRM-UNet: Backbone-Agnostic Implicit Refinement for Enhanced Pancreatic CT Segmentation*, **Applied Intelligence**, March 2026. [DOI](https://doi.org/10.1007/s10489-026-07162-9) · [Tables 1–2](https://link.springer.com/content/pdf/10.1007/s10489-026-07162-9.pdf#page=8) | 1 | 1 | 3 | Add a coordinate-based head that refines uncertain boundary points after the gated model’s coarse prediction. On legacy NIH pancreas CT, adding implicit refinement to a **plain 3D U-Net** raised Dice from **80.67% to 83.26%** and lowered HD95 from **15.23 to 12.78 mm**. **Indirect for this backbone.** Compare with a similarly sized convolutional refinement head. **High effort.** Extra sampling adds inference cost, and local refinement may struggle when the coarse prediction misses an entire region. |

## Recommended first experiments

Run **ablations 1 and 2** first after approval. The four arms are the released Attention U-Net, the same-width ungated U-Net, the capacity-matched ungated U-Net, and the globally conditioned Attention U-Net. At one seed per fold, that is **20 training fits**. This comparison can distinguish a general gate benefit, an advantage over extra capacity, and a benefit from spatial conditioning before introducing a new method.

For the first improvement experiment, add **channel weighting alone** to the original spatial gate on the same folds. That is the most direct way to test whether the strongest published gate result transfers to this 3D checkout.

## Ablation 3 execution sequence

**Question.** Does the Attention U-Net's advantage over the same-width ungated U-Net persist with 14 labeled training scans? The 56-scan reference comes from ablation 1. [Ranked comparison](#1-ranked-ablation-plan) · [Full-data report](ablation_study/ablation_01/report.md)

1. **Freeze the patient subsets and settings.** Generate five candidate draws per fold from the original 56 training patients. Each seeded draw contains 14 unique patients. Use the same draw in both arms. Retain each fold's original eight validation and 16 test patients. Each fit uses the ablation 1 preprocessing, augmentation, initialization, fused Dice loss, Adam, TF32, and batch size 2. Use 28,000 optimizer updates, half the learning rate every 7,000 updates, and check full-volume validation Dice every 280 updates. Select the best validation Dice checkpoint, with ties going to the earliest check.
2. **Run the six-fit validation pilot.** Train both arms on the first three frozen subsets of fold 0. Run one fit per available A5000 in parallel. Preserve these fits for the final study. Record the paired Dice gap on the eight inner validation patients for each subset.
3. **Pause for repeat-count approval.** Report the three validation gaps and their sample standard deviation, s. Use s divided by the square root of the repeat count as a rough estimate of uncertainty from choosing the training subset. The planning target is 0.5 Dice percentage points. Three repeats are the default when the estimate meets the target. Present five when the spread favors more repeats, and discuss a second-fold pilot if the one-fold estimate is borderline. Ask the user to approve the repeat count before launching the remaining fits.
4. **Complete the approved count.** Three repeats use 30 fits in total, with 24 after the pilot. Five repeats use 50 fits in total, with 44 after the pilot. Reuse the six pilot fits and launch the remaining paired fits on the frozen subsets, one per available A5000.
5. **Freeze checkpoints and evaluate.** After the approved fits finish, freeze the selected checkpoints and score the original held-out folds. Compare the gated-minus-ungated Dice gap at 14 scans against the same gap at 56 scans. Average repeated effects within each patient for the paired analysis. Report paired uncertainty and variation across subsets and folds, plus the shared secondary metrics. Publish the report and key results in the ablation 3 folder.

## Ablation 5 execution sequence

**Question.** Does sigmoid improve convergence over spatial softmax, including after matching the initial mean gate strength? Reuse the five ablation 1 sigmoid checkpoints and complete validation histories. Train raw and gain-matched spatial softmax from scratch on all five folds. [Ranked comparison](#1-ranked-ablation-plan) · [Sigmoid reference](ablation_study/ablation_01/report.md)

1. **Freeze the training-only calibration.** Run the released initialized sigmoid model over the first epoch's 56 seeded training patches per fold, using the original augmentations and batch size 2. At each of the six heads, average its coarse-grid sigmoid coefficients across patches. Multiply the corresponding softmax mask by its grid size times that mean. Freeze each factor per fold and head for training and inference. Raw softmax normalizes the same logits over space, and gain matching fixes the initial mean while retaining spatial competition.
2. **Train the two controls.** Change only the normalizer on both heads at each of the three gated skips. Use the existing spatial softmax branch and preserve grid conditioning, interpolation, output transforms, four-scale fusion, and the original training protocol. Each fit uses 1,000 epochs, TF32, and validation every 10 epochs. Use up to four idle A5000s with one fit per GPU in a detached server session. Select the highest mean validation Dice checkpoint, with ties going to the earliest epoch.
3. **Measure convergence and gate behavior.** Plot validation Dice against optimizer updates and summarize the mean of the 25 scheduled validation checks through epoch 250. On the original inner validation scans, measure per-head coarse-mask mean, effective spatial support, and the Dice-loss gradient norm for the logit projections at initialization and the selected checkpoint.
4. **Freeze, score, and report.** Score all three variants on the same 80 held-out cases after freezing the 15 checkpoints. Report paired Dice with 95% intervals and fold sensitivity, the shared secondary metrics, and the raw versus gain-matched pattern. Save the report and key outputs under ablation 5. [Live status](ablation_study/ablation_05/status.md)

## Phase 2: additional datasets and baseline models

**Scope.** Phase 1 studied the Attention U-Net on one cohort, NIH Pancreas-CT v2. Phase 2 asks whether its behavior holds on other data and how it compares with other architecture families. Attention U-Net stays the main focus, and the ablations remain about this method. The other models are comparison baselines.

### Datasets

| Role | Dataset | Use | Status |
|---|---|---|---|
| Phase 1 reference | **NIH Pancreas-CT v2** (80 cases) | Train and evaluate with the frozen 5-fold protocol | Done |
| External test | **WORD** (CT, same organ and modality, different cohort) | **Inference only.** Score models trained on NIH, pancreas label only, to measure transfer across cohorts | Planned |
| Train and evaluate | **AMOS22-CT** | Train and evaluate every model on abdominal CT, replacing the unavailable CT-150 as the multi-organ source | Planned |
| Train and evaluate | **AMOS22-MRI** | Train and evaluate every model on a different modality (abdominal MRI) | Planned |

**Decision on CT-150.** The paper describes CT-150 as 150 abdominal CTs from patients with gastric cancer, with a 120/30 split. It names no source institution, and neither the paper nor the searches found a release statement. Treat it as unavailable and do not claim to reproduce it. The paper also disagrees with itself on which organs are labelled, because the text lists pancreas, liver and spleen while Table 1 reports spleen and kidney. [Paper, Section 3](https://arxiv.org/html/1804.03999v3#S3)

**Dropped candidates.** MSD Hippocampus was considered for a second modality and dropped. Its volumes are already cropped around the target, so the localization problem that attention gates address is largely absent, and its small volumes would need a separate crop configuration. MSD Spleen, MSD Pancreas, BTCV and CHAOS were considered and are not part of this phase.

**AMOS22 facts checked against the sources.** [Zenodo record](https://zenodo.org/records/7155725) · [Dataset paper](https://arxiv.org/abs/2206.08023)

- The Zenodo record is one file, `amos22.zip`, **24.2 GB**, licensed CC BY 4.0. MRI cannot be downloaded separately from CT.
- The collection has 500 CT and 100 MRI scans with voxel-level annotation of 15 abdominal organs. Patients were diagnosed with abdominal tumors or abnormalities at two hospitals in Shenzhen and scanned on eight machines.
- The paper's Table 2 splits CT into 200 train, 100 validation and 200 test, and MRI into 40, 20 and 40. Test is an out-of-distribution split by scanner. Train plus validation gives **300 CT and 60 MRI**.
- The paper does not state whether test labels are public. It mentions benchmark servers. Check for a `labelsTs` folder in the archive before relying on the test scans.
- The paper lists the organs in this order: spleen, right kidney, left kidney, gallbladder, esophagus, liver, stomach, aorta, inferior vena cava, pancreas, right adrenal gland, left adrenal gland, duodenum, bladder, prostate/uterus. The integer index of each label was **not** verified. Read it from the archive's `dataset.json`.
- MRI shifts strongly between scanners. The paper's UNet scores 86.05% mDice on the in-distribution MRI test split and 64.07% on the out-of-distribution one. CT shows no such gap (88.87% versus 89.04%).

**Reference numbers from the AMOS paper (Table 4, validation mDice).** These use the authors' nnU-Net-based setup on the official split, so use them only to sanity-check the ranking of model families, not to compare individual scores.

| Model | CT-val | MRI-val |
|---|---:|---:|
| UNet | 88.87 | 85.59 |
| Swin UNETR | 86.37 | 75.7 |
| UNETR | 78.33 | 75.3 |

**Open protocol decisions (not yet made).**

- **Label set per dataset.** Decide whether AMOS training is binary pancreas, to match phase 1, or multi-class. A multi-class choice would mimic the paper's CT-150 setting, for example pancreas, liver and spleen plus background.
- **Split.** The labeled pool is train plus validation. Decide between fixed patient-level 5-fold cross-validation, as in phase 1, and the official split. With 60 MRI scans, five folds leave about 12 test scans per fold, so intervals will be wide and the report must say so. Folding across scanners mixes Prisma and Signa domains and flatters results compared with an unseen scanner.
- **MRI preprocessing.** Per-volume intensity normalization instead of HU windowing, a spacing check, and an optional bias-field correction.
- **WORD inference.** Each model has five fold checkpoints. Choose one rule for all models, either mean over the five checkpoints or logit ensemble, and map the WORD label to pancreas only. Resample to 2 mm and normalize as on NIH.
- **Ablations on new data.** Decide whether ablations 1–5 are repeated on AMOS or only the model comparison is run there. The model comparison alone is 25 fits per dataset.

### Models

The list is fixed. Families are assigned by the building block, because every model here is encoder-decoder shaped.

| Family | Model | Source and status | Input | Role |
|---|---|---|---|---|
| CNN (U-Net) | **3D U-Net** | Çiçek et al., MICCAI 2016. Published. Already in the repo (`unet_3D`, `unet_ct_dsv`) | 3D | Baseline |
| CNN (U-Net + gates) | **Attention U-Net** | Oktay et al., MIDL 2018. Published. Already in the repo | 3D | **Main focus, ablations apply here** |
| CNN (ConvNeXt) | **MedNeXt-v2** | [arXiv 2512.17774](https://arxiv.org/html/2512.17774v1), late 2025. **Preprint.** Code is released within the nnU-Net repository | 3D | Modern CNN baseline |
| CNN (efficient, hybrid-capable backbone) | **SegMate** | [arXiv 2602.23903](https://arxiv.org/abs/2602.23903). The arXiv comment field says "Accepted at IEEE Big Data", not verified at the venue | **2.5D** | Efficiency reference |
| Transformer (hybrid) | **Swin UNETR** | Hatamizadeh et al., BrainLes 2021. Published. Available in MONAI | 3D | Transformer baseline |

**Notes on each choice.**

- **MedNeXt-v2** is a preprint. If only published models are acceptable, use MedNeXt v1 (MICCAI 2023) and say so.
- **SegMate** is a U-Net-style CNN with squeeze-and-excitation and CBAM attention. Its backbone is selectable between EfficientNetV2-M, MambaOut-Tiny and FastViT-T12. MambaOut is a gated CNN, not a state-space model. The network processes single slices, with three adjacent axial slices fused as input and predictions stacked back into volumes. It needs its own 2.5D data path and should be reported with GFLOPs and peak VRAM. In its own paper nnU-Net 2D scores 94.99% Dice on TotalSegmentator against 93.51% for SegMate, so its aim is efficiency, not accuracy. Fix which backbone is used before training. [Code repository](https://github.com/andreibunea99/SegMate), not yet inspected.
- **Swin UNETR** keeps a CNN decoder. The paper's inputs must be divisible by 32.
- **Coverage.** The list has four CNN models and one Transformer, and no state-space (Mamba) model. Conclusions must stay at the level of these five models and not be generalized to Transformers or Mamba networks. The AMOS paper found that UNet beat UNETR, nnFormer and Swin UNETR with far fewer parameters, so Transformer models trained from scratch on small data may trail the U-Net. That would be a valid result.
- **Considered and dropped.** xLSTM-UNet, UNETR++, SegMamba, nnU-Net ResEnc and nnFormer were discussed and are not in this phase. xLSTM-UNet is a preprint with no venue found and no repository link.

**Comparison rules.** Use the phase 1 folds, seed policy, crop, augmentation, batch size, optimizer budget and checkpoint rule on every model, except where a model needs a documented change such as input divisibility or the 2.5D path. Train from scratch, with no pretrained weights. Report Dice, recall, precision, ASSD, parameters, GFLOPs, warmed inference time and peak GPU memory, with paired patient-level intervals as in phase 1.

**Compute.** Five models and five folds give 25 fits per dataset. NIH is already done for 3D U-Net and Attention U-Net, so it needs 15 more fits for the other three models. AMOS-CT and AMOS-MRI need 25 fits each. WORD needs inference only. Keep the four-GPU cap from phase 1.

### Phase 2 sequence

1. Check disk space and download the 24.2 GB AMOS archive. Read `dataset.json` and the folder layout, then fix the label indices and whether test labels exist.
2. Resolve the open protocol decisions above and freeze folds and seeds for AMOS-CT and AMOS-MRI.
3. Add loaders and preprocessing for AMOS and WORD. The repo's loaders cover only older cohorts, and the phase 1 runner is outside this checkout.
4. Integrate the three new models and check input shapes, parameter counts and one-batch training on NIH. Fix the SegMate backbone.
5. Train the models on NIH, AMOS-CT and AMOS-MRI. Freeze checkpoints before any held-out scoring.
6. Run inference on WORD with the frozen NIH checkpoints and report transfer.
7. Report the comparison, with effect sizes and intervals, and state the preprint status of MedNeXt-v2 and SegMate where used.

## Progress checklist

- [x] Review and approve the plan and first-phase scope.
- [x] Verify CT–mask geometry and freeze the patient folds, seeds, and evaluation protocol. All 80 CT–mask pairs passed geometry checks. The five patient folds and seed 20261205 are shared by both ablations. [Frozen folds and protocol](ablation_study/ablation_01/reproduction.json)
- [x] Run ablation 1 and record paired metrics and computational cost. [Ablation 1 report](ablation_study/ablation_01/report.md)
  - [x] **Gates help compared with a standard U-Net.** The same-width comparison supports a recall gain of 2.55 percentage points (95% CI +1.08 to +4.04). Its Dice interval spans zero.
  - [ ] **Gates improve Dice beyond added capacity.** The gain of 0.14 percentage points against the capacity-matched U-Net (95% CI −0.65 to +0.94) remains inconclusive. This claim stays open for further inspection.
- [x] Run ablation 2 and record paired metrics and mask separation. [Ablation 2 report](ablation_study/ablation_02/report.md)
- [x] Review first-phase results and choose the next comparison. [Ablation 3 sequence](#ablation-3-execution-sequence)
- [x] Complete the ablation 3 validation pilot. [Pilot report](ablation_study/ablation_03/pilot.md)
- [x] Approve the ablation 3 repeat count after reviewing the pilot. **Five repeats per fold.**
- [x] Finish ablation 3 training, held-out scoring, and reporting. [Ablation 3 report](ablation_study/ablation_03/report.md)
- [x] Finish ablation 4 training, gradient diagnostics, and held-out scoring. The original gradient rule gained 1.40 Dice percentage points and 2.37 recall points. [Ablation 4 report](ablation_study/ablation_04/report.md)
- [x] Approve the ablation 5 sigmoid-versus-softmax protocol and four-GPU cap. [Ablation 5 sequence](#ablation-5-execution-sequence)
- [x] Freeze per-fold, per-head scaling factors from the training patches.
- [x] Finish all ten softmax training fits and freeze the 15 evaluation checkpoints.
- [x] Finish ablation 5 diagnostics, held-out scoring, and reporting. [Ablation 5 report](ablation_study/ablation_05/report.md)
- [x] Choose phase 2 datasets (WORD inference, AMOS22-CT and AMOS22-MRI) and models (3D U-Net, Attention U-Net, MedNeXt-v2, SegMate, Swin UNETR). [Phase 2](#phase-2-additional-datasets-and-baseline-models)
- [ ] Download AMOS22, then fix label indices and test-label availability.
- [ ] Resolve the open protocol decisions and freeze AMOS folds and seeds.
- [ ] Add AMOS and WORD loaders and the three new models.
- [ ] Train and evaluate on NIH, AMOS-CT and AMOS-MRI.
- [ ] Run WORD inference and write the phase 2 report.
