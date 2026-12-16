# Phase 2 Step 3 on Kaggle

Run the 15 new NIH fits for [Step 3](../../attention-unet-research-plan.md#3-complete-the-nih-training) using the project's [Kaggle notebook rules](../../KAGGLE_NOTEBOOK_RULES.md). Use the frozen five patient folds. Each fold has 56 training, eight inner-validation, and 16 held-out cases. The two reference models reuse the ten Phase 1 NIH checkpoints. Scoring the held-out folds is Step 6, after the complete NIH and AMOS checkpoint release is frozen.

## 1. Upload the NIH cache

Upload **phase2-nih-cache.zip** from `data/.downloads/` as one **private** Kaggle dataset. Invite teammates to the dataset separately from the notebooks. Attach the version whose `phase2_nih_manifest.json` SHA256 is `09a63fff2a6a1b56b3e2c7f15d987bb1ce4dbbc375adf2b048f0781592f7db36`. The notebooks already pin this digest. The archive is 1.22 GB and unpacks to about 2.21 GB. It contains the 80 preprocessed image/mask pairs and the original manifest as plain files. Kaggle can unpack the outer ZIP automatically. [Kaggle dataset documentation](https://www.kaggle.com/docs/datasets) · [Kaggle notebook documentation](https://www.kaggle.com/docs/notebooks)

In the dataset description, cite Roth et al., *Data From Pancreas-CT (Version 2)*, TCIA, and the IDC *Pancreas-CT-SEG* conversion. Mention that the team exported the project’s 2 mm resampled arrays and froze the patient folds. TCIA lists the CT data under CC BY 3.0. Zenodo lists its segmentation conversion under CC BY 4.0. [TCIA CT release and citation](https://doi.org/10.7937/K9/TCIA.2016.tNB1kqBU) · [IDC segmentation conversion](https://doi.org/10.5281/zenodo.12130276)

To rebuild the local archive at a fresh location, run from the project root.

```bash
python -m phase2.kaggle_data --cache data/.phase2-cache/nih \
  --output /path/to/phase2-nih-cache.zip
```

Rebuild the notebooks if a verified export changes the manifest digest. Use the same archive and notebook source across a fold’s continuation sessions.

## 2. Profile one session per model

1. Import [MedNeXt](mednext.ipynb), [SegMate](segmate.ipynb), or [Swin UNETR](swin_unetr.ipynb) into a private Kaggle notebook. In Settings, select **GPU T4 ×2** and enable **Internet**. Attach the private NIH dataset.
2. Run the notebook with the dataset attached. The notebook tries to shallow-clone the pinned `curr` revision anonymously in `/kaggle/working`. If GitHub access is unavailable, it clones the verified Phase 2 source included in the notebook. Either path uses the same pinned training code and fetches the public source for the assigned model. Teammates need access to the private GitHub repository to download a notebook from it. Kaggle runs require no GitHub token.
3. Use `MODE = "probe"` with the first proposed fold IDs. The probe performs six updates at the planned patch shape, predicts a full inner-validation volume, and exercises checkpoint save, inspection, strict reload, and ZIP output on both cards. It measures each card's warmed update time, validation time and peak memory. Check that both `gpu0 |` and `gpu1 |` log `CUDA ready on` followed by a fold estimate and that `timing.json` is in `results.zip`. The notebook keeps Kaggle's preinstalled torch stack and requires PyTorch 2.6 or newer for the checkpoint inspector.
4. Check that the probe passed the 30% GPU memory headroom requirement. If it fails, keep the ZIP and share the log so the team can review a compatible recipe before starting the fits. If it passes, launch full training in a fresh session.

For a longer timing pass, import the [T4 runtime profile](t4_runtime_profile.ipynb) with the same NIH dataset. It benchmarks all three baselines on fold 0 and compares SegMate prefetching, validation batching, and crop-aware sampling. The crop-aware job checks eight seeded samples before timing. Read the per-model reports under `timings/` in `results.zip`. For training, use the notebook for the chosen model.

## 3. Run assigned folds

Keep training and inner validation together in **one template per model** and run one independent fold per T4. Start with `FOLDS = [0, 1]` in `MODE = "train"`. In `results.zip`, check that both IDs appear in `run-status.json` under `complete_folds`. Archive the ZIP, then open a fresh session for the same model with `FOLDS = [2, 3]` and an empty `RESUME_MANIFEST_SHA256`. Run `FOLDS = [4]` the same way after completing 2 and 3. If an assigned fold is paused, use the continuation steps below. Track all 15 model and fold pairs in the [results directory](../../phase2_step3_results/README.md) and coordinate with teammates under the four-GPU project cap.

The notebooks retain the frozen seed `20261205`, `160 × 160 × 96` crop, original CT processing and augmentations, effective batch of two, 28,000 Adam updates, and a full-volume inner-validation check every 280 successful updates. The initial learning rate is `1e-4` and halves every 7,000 updates. Validation uses FP32 inference and 50%-overlapping tiles. The earliest checkpoint with the highest mean pancreas Dice wins.

The T4 training recipe uses **FP16 automatic mixed precision**. MedNeXt and Swin UNETR accumulate two one-sample microbatches. SegMate preserves a physical batch of two for its BatchNorm layers. This runtime choice differs from the Phase 1 A5000 TF32 setup and is recorded in every fit. Preserve the recipe and notebook build across continuation sessions. Use the actual runtime and checkpoint metadata when interpreting comparisons to the Phase 1 references.

### Resource and timeline estimates

| Stage | GPU 0 | GPU 1 | Storage and progress |
|---|---|---|---|
| Setup and input staging | Idle | Idle | One local scratch copy of assigned NPYs, up to 2.21 GB for all 80 cases. Two I/O threads stage and hash the input. The preflight requires at least 6 GiB free scratch. Setup reports active commands every 30 seconds. |
| Probe | Six updates, one inner-validation volume, checkpoint round trip | Same work on the second requested fold | Both cards run the original patch shape. Workers log GPU peaks, and the notebook asserts at least 30% headroom on each card. A 20-minute probe guard catches a failed or stalled profile. |
| Fit queue | One fold at a time | One fold at a time | Each worker gets one torch CPU thread and one prefetch thread. Fit logs report elapsed time, updates, validation Dice, peak GPU memory and projected remaining time. The supervisor surfaces both worker logs at least every 45 seconds. |
| Package | Idle | Idle | Streaming ZIP uses disk for one selected checkpoint per fold plus one Adam resume checkpoint per incomplete fold. Float32 model weights take roughly four bytes per parameter. The resumable model and Adam tensors total roughly 12 bytes per parameter. Checkpoints and raw volumes stay out of Git. |

Kaggle documents a 12-hour session and 20 GB saved output. The notebook reserves time for packaging before 11.5 hours and pauses at a recoverable validation boundary when the next block will exceed the available time. The per-GPU estimate is 100 validation blocks per fresh fold, using the measured 280-update time, an estimate for eight validation volumes, and checkpoint I/O. Actual runtime and per-card VRAM depend on the probe. A fold may need multiple sessions. [Kaggle T4 and session specifications](https://www.kaggle.com/docs/notebooks)

New notebook runs use symmetric soft Dice smoothing, which keeps the loss in `[0, 1]` for empty masks.
The corrected recipe is recorded as `soft_dice_symmetric_smoothing` in `fit.json`. To use it for a fold,
start a fresh run with an empty `RESUME_MANIFEST_SHA256`. Preserve the original notebook for any
paused run you want to continue. Record the loss recipe alongside server and prior notebook results.

### Resume after a session boundary

1. Download `results.zip` after every session. Read `run-status.json` for complete, paused and unstarted folds. On a failure, check `session-status.json` and the logs for the last committed validation check. A completed fold contains `complete.json`. An incomplete fold with saved state is listed in `resume-index.json`.
2. Make a flat continuation archive from the results ZIP on a machine with this checkout. Set the file name for the corresponding model.

   ```bash
   python -m phase2.kaggle_session /path/to/results.zip \
     /path/to/phase2-nih-mednext-resume.zip
   ```

3. Upload the continuation archive as a private Kaggle dataset, attach it alongside the same NIH dataset, and paste the printed digest into `RESUME_MANIFEST_SHA256`. Set `MODE = "train"` and include the paused IDs in `FOLDS`. Keep each shard's latest continuation in its own Kaggle dataset or dataset version. After the probe, check the line beginning `Restored fold` for the recovered update. The worker verifies and restores the model, Adam, scheduler, scaler and RNG state.
4. Save completed fold results and retain the selected weights in the team archive. Plan Step 6 separately once all the required model checkpoints are frozen.

Kaggle output is `results.zip`. It includes session config, whether the checkout came from GitHub or the embedded source, original data and split hashes, external source revisions, the exact code snapshot, runtime and probe information, worker logs, per-check and per-case inner-validation Dice, validation loss curves as CSV, selected weights, and continuation state where applicable. The NIH arrays are staged in scratch and excluded from the ZIP.

## Regenerate or verify the notebooks

From the project root, run the builder against the exported data. Add `--check` to verify reproducible notebooks against the checked-out source. The builder defaults to the published base revision embedded in these notebooks. Use `--revision` with a new published commit to update that pin.

```bash
python scripts/build_kaggle_phase2.py --cache-zip data/.downloads/phase2-nih-cache.zip
python scripts/build_kaggle_phase2.py --cache-zip data/.downloads/phase2-nih-cache.zip --check
```
