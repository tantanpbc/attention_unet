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

## Phase 1 progress checklist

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

## Phase 2: additional datasets and baseline models

Measure how Attention U-Net compares with four baselines on NIH Pancreas-CT v2, AMOS22-CT, and AMOS22-MRI. Use WORD once at the end to measure how the NIH-trained models transfer to a different abdominal CT cohort. Phase 2 compares the five models. The Phase 1 ablations remain the record of the controlled architecture experiments.

### Datasets

| Dataset | Role and endpoints | Evaluation set | New fits |
|---|---|---|---:|
| **NIH Pancreas-CT v2** | Binary pancreas segmentation | The original five patient folds across 80 cases | 15 |
| **AMOS22-CT** | Pancreas, liver, and spleen segmentation | Five patient folds from the labeled CT pool | 25 |
| **AMOS22-MRI** | The same three organs, with models trained independently on MRI | Five patient folds from the labeled MRI pool | 25 |
| **WORD** | Final external evaluation of pancreas segmentation with frozen NIH checkpoints | The 30 official test cases | 0 |

**Scope and dataset context.** AMOS22 provides a public multi-organ comparison. The original paper's CT-150 cohort has no verified public release, and its methods text lists organs that differ from the rows in Table 1. The AMOS paper reports scanner-related performance differences, especially on MRI. Interpret scanner-mixed folds in light of that difference and use published AMOS numbers as context for the authors' protocol. [Attention U-Net paper, Section 3](https://arxiv.org/html/1804.03999v3#S3) · [AMOS paper](https://arxiv.org/abs/2206.08023)

### Models

| Family | Model and implementation | Input | Role |
|---|---|---|---|
| CNN | **Same-width 3D U-Net** · released `unet_ct_dsv` | 3D | Ungated control with the same channel widths |
| CNN with gates | **Attention U-Net** · released `unet_ct_multi_att_dsv` | 3D | Main model with the original multi-gate architecture |
| ConvNeXt CNN | **MedNeXt v1-S** · official MICCAI 2023 implementation | 3D | Modern CNN baseline with a released implementation |
| Efficient CNN | **SegMate with EfficientNetV2-M** · authors' research implementation | 2.5D | Efficiency comparator with three-slice input |
| Hybrid Transformer | **Swin UNETR** · MONAI implementation | 3D | Transformer encoder with a CNN decoder |

Use **65 new training fits**. The NIH comparison reuses ten checkpoints from Phase 1 and adds 15 fits for the three new models. AMOS22-CT and AMOS22-MRI each use 25 fits. The conclusions apply to these five implementations and their training conditions. [Phase 1 models and checkpoint provenance](ablation_study/ablation_01/reproduction.json)

### Phase 2 sequence

#### 1. Pin the models and phase-wide training controls

- Reuse the Phase 1 U-Net and Attention U-Net model definitions. Use **MedNeXt v1-S** for the ConvNeXt slot and record the official source revision. The v2 preprint links to nnU-Net, and the maintainers described its release as pending when it was checked. [MedNeXt v1 implementation](https://github.com/MIC-DKFZ/MedNeXt) · [MedNeXt-v2 release discussion](https://github.com/MIC-DKFZ/nnUNet/issues/3022)
- Pin **SegMate with EfficientNetV2-M** and disable pretrained encoder weights. Feed three adjacent axial slices through its slice-fusion path, predict the center slice, and stack the predictions into 3D volumes. Use the same in-plane crop and document the slice sampling and border handling. [SegMate reference code](https://github.com/andreibunea99/SegMate)
- Pin the **MONAI Swin UNETR** version and configuration. The Phase 1 `160 × 160 × 96` crop is divisible by 32 along each axis. Verify the input and full-resolution output shapes for all models. [MONAI architecture documentation](https://monai.readthedocs.io/en/1.5.2/networks.html#swinunetr)
- Train every new fit from scratch. Use Phase 1's seed `20261205`, augmentations, effective batch size of **2**, and **28,000 Adam updates**. Start at `1e-4` and halve the learning rate every **7,000 updates**. Use Dice loss on the final logits, retaining the released fusion for the two Phase 1 architectures. Check full-volume pancreas Dice on the inner validation set every **280 updates**. Select the highest mean validation Dice with the earliest check breaking ties. Record architecture-specific input differences and the runtime configuration. [Phase 1 training protocol](ablation_study/ablation_01/report.md#methods)

#### 2. Verify the runner before queuing fits

Bring the reusable code from the archived Phase 1 runner into the Phase 2 workflow. Verify the hashes of the five existing NIH checkpoints per reference model. Check model construction, one training update, validation, checkpoint save and resume, and full-volume scoring. Confirm that the shared inference adapter reproduces single-checkpoint Phase 1 predictions on an NIH validation case. Profile representative runs for time, RAM, and peak GPU memory before giving a completion estimate.

Run one fit per GPU in a detached server session under the **four-GPU cap**. Save restartable checkpoints and log progress by fit and validation check. Use the notebook rules for any Kaggle execution, including the end-to-end toy pass and recoverable ZIP output. [Phase 1 checkpoint provenance](ablation_study/ablation_01/reproduction.json) · [Kaggle notebook rules](KAGGLE_NOTEBOOK_RULES.md)

#### 3. Complete the NIH training

Use the frozen **56 training / 8 validation / 16 test** split in each NIH fold. Train MedNeXt v1-S, SegMate, and Swin UNETR across all five folds. Save the validation histories and hashes of the selected 15 checkpoints. Verify the ten Phase 1 reference checkpoints in the same release manifest. Use the inner validation scans for any training and checkpoint decisions. [Frozen NIH folds](ablation_study/ablation_01/reproduction.json)

#### 4. Prepare AMOS22-CT and AMOS22-MRI

Get the official **24.2 GB** CT and MRI archive and its metadata. Verify storage, checksum, image–mask matches, modality, spacing and geometry, and the organ IDs in `dataset.json`. Map pancreas, liver, and spleen to three foreground classes with background. Resample images to **2 mm isotropic** and masks with nearest-neighbor interpolation. Normalize MRI intensities per volume and use the Phase 1 CT intensity normalization for CT.

Build five patient-level folds within each modality from the labeled training and validation pools. The organizers released the official test images without ground truth. If the labeled pools contain the expected **300 CT** and **60 MRI** scans, target approximately **210/30/60 CT** and **42/6/12 MRI** for training, inner validation, and outer testing in each fold. Verify those counts from the release, group scans by patient, record scanner balance where metadata permits, and freeze the split, seed, and preprocessing manifests. The small MRI test folds limit precision. [Official AMOS22 archive and metadata](https://zenodo.org/records/7262581) · [Challenge release announcement](https://amos22.grand-challenge.org/Home/)

#### 5. Complete the AMOS training

Train all five models from scratch on the five CT folds and the five MRI folds. Use the phase-wide update budget and select checkpoints on inner validation pancreas Dice. Verify that both modality pipelines load all four output classes and reconstruct valid full-volume masks. Record validation histories, selected checkpoints, and deviations for the **25 CT fits and 25 MRI fits**.

#### 6. Freeze the checkpoints and score the NIH and AMOS folds

Verify the selected checkpoints for all five models on all three training cohorts. Score the original held-out folds after the checkpoint release is frozen. Use one out-of-fold prediction per patient and model. Report pancreas Dice as the primary endpoint, with liver and spleen results on AMOS. Use paired patient-level 95% intervals and show fold sensitivity. Include recall, precision, and average symmetric surface distance (ASSD), with counts for empty predictions and undefined distances. [Phase 1 evaluation conventions](ablation_study/ablation_01/report.md#measured-held-out-results)

#### 7. Run WORD once as the final held-out evaluation

Start this evaluation after **all NIH, AMOS22-CT, and AMOS22-MRI training is complete and the checkpoint selections are frozen**.

1. Stage the official 30 test scans and masks. Match by case ID, verify image–mask geometry and the pancreas label, remap to pancreas and background, and freeze the case list and source versions. NIH and WORD both provide abdominal CT with pancreas annotations and differ in clinical cohort and acquisition. This stage measures transfer to a new cohort. [WORD paper](https://arxiv.org/html/2111.02403#S3) · [WORD test masks](https://github.com/HiLab-git/WORD/blob/main/WORD_V0.1.0_labelsTs.zip) · [NIH dataset](https://www.cancerimagingarchive.net/collection/pancreas-ct/)
2. Apply Phase 1 CT normalization, 2 mm resampling, and 50%-overlapping full-volume tiles. For each model, average the tile logits and the logits of its five frozen **NIH-trained** checkpoints on the same grid. Produce one pancreas segmentation per model and patient. This is **750 checkpoint–volume predictions** across the five ensembles.
3. Score all five ensembles together on the frozen WORD cases. Save one metric row per patient and model, and report paired pancreas Dice with a 95% interval, recall, precision, and ASSD. Use the NIH and AMOS inner validation sets for model decisions throughout the study.

#### 8. Publish the Phase 2 report

Save a comparison report, per-patient metrics, paired effects, fold summaries, and the manifests needed to reproduce the runs. Report parameters, GFLOPs, warmed full-volume inference time, and peak GPU memory on comparable hardware. The WORD timing covers an entire five-checkpoint ensemble. NIH and AMOS timing covers one selected out-of-fold model per patient. Keep raw datasets, caches, and model weights in the server archive and link the relevant configs and checkpoint hashes from the report.

### Phase 2 progress checklist

- [x] Choose the datasets and model families.
- [x] Place the single held-out WORD evaluation after all training.
- [ ] Pin model versions, training configs, and the shared checkpoint selection rule.
- [ ] Verify the runner, reference weights, resume behavior, and expected runtime and memory.
- [ ] Complete 15 new NIH fits and record the 25 selected NIH checkpoints.
- [ ] Verify the AMOS archive, label IDs, case counts, and CT/MRI geometry.
- [ ] Freeze AMOS patient folds, seeds, and preprocessing.
- [ ] Complete the 25 AMOS22-CT fits.
- [ ] Complete the 25 AMOS22-MRI fits.
- [ ] Freeze the checkpoint release and score the NIH and AMOS held-out folds.
- [ ] Verify the 30 official WORD test pairs and freeze the evaluation manifest.
- [ ] Score the five NIH ensembles in one final WORD evaluation.
- [ ] Publish the Phase 2 report and verify the reproducibility artifacts.

## Progress checklist

- [x] Complete the Phase 1 ablations and publish their reports. [Phase 1 checklist](#phase-1-progress-checklist)
- [ ] Complete the Phase 2 training, held-out model comparisons, and final WORD evaluation. [Phase 2 checklist](#phase-2-progress-checklist)
- [ ] Publish and review the Phase 2 report.
