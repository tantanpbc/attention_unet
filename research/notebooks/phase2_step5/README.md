# Phase 2 Step 5 AMOS22-MRI on Kaggle

Use these notebooks for the same-width 3D U-Net, Attention U-Net, and SegMate fits in [Phase 2 Step 5](../../attention-unet-research-plan.md#5-complete-the-amos22-mri-training). Each model uses the same five frozen MRI folds with 42 training, six inner-validation, and 12 held-out cases. Use the [Kaggle notebook rules](../../KAGGLE_NOTEBOOK_RULES.md) and collect fold records in the [Step 5 results folders](../../phase2_step5_results/README.md).

## Attach the MRI cache

Upload `data/.downloads/phase2-amos-mri-cache.zip` as a private Kaggle dataset and grant each teammate access. The 598 MiB archive unpacks to about 1.01 GiB of plain NPY arrays and manifests. It contains the 60 pre-normalized MRI image and mask pairs. The notebook finds the dataset by content using this SHA256 for `phase2_amos_mri_manifest.json`.

```text
252cbd4f8e9423f3a603ccc9431946b309d006fe21ac13c5b5b0dd351c3367f4
```

Use the same verified upload and notebook build in every continuation session. Cite the official AMOS22 release and describe the 2 mm resampling, nonzero-voxel MRI standardization, organ remapping, and frozen folds in the Kaggle dataset description. [AMOS22 release](https://zenodo.org/records/7262581)

## Run the assigned folds

1. Import [U-Net](unet.ipynb), [Attention U-Net](attention_unet.ipynb), or [SegMate](segmate.ipynb). Select **GPU T4 ×2**, enable **Internet**, and attach the MRI cache. Use a Kaggle image with preinstalled PyTorch 2.6 or later for checkpoint inspection. The pinned GitHub checkout has an embedded source fallback.
2. Run `MODE = "probe"` with `FOLDS = [0, 1]` or the assigned pair. Check both `CUDA ready on Tesla T4` lines, the peak reserved VRAM and estimated fold time, and `timing.json` in `results.zip`. The probe checks six updates, a full inner-validation volume, checkpoint save and reload, and output packaging on each GPU.
3. Start a fresh session with `MODE = "train"` and the same assigned folds. Verify both workers launch after the automatic probe. Run the next pair with `FOLDS = [2, 3]`, then `FOLDS = [4]` in a fresh session. Coordinate fold IDs with teammates before launching. Check `run-status.json` and download `results.zip` after each session.
4. Save the ZIP locally and record completed folds in the [results folders](../../phase2_step5_results/README.md). Step 6 handles held-out scoring after the checkpoint release.

All three models train from scratch with four outputs for background, pancreas, liver, and spleen. The notebooks use 28,000 successful Adam updates, the original `160 × 160 × 96` crop and seeded augmentation, and a physical batch of two. SegMate trains on a three-slice input for each example and reconstructs full volumes for validation. T4 training uses FP16 AMP and FP32 validation. Keep these runtime details with results for comparisons to server TF32 fits. Inner validation runs every 280 updates, and the earliest checkpoint with the highest mean pancreas Dice is selected.

## Session and storage plan

| Stage | GPU 0 | GPU 1 | Resources and progress |
|---|---|---|---|
| Setup and cache staging | Idle | Idle | Allow at least 6 GiB free scratch for the preflight and 8 GiB when queueing several SegMate folds. Staged MRI arrays use up to 1.01 GiB and are read from local memmaps. Setup commands report activity every 30 seconds. |
| Probe | First assigned fold | Last assigned fold | Each worker measures update time, full-volume validation, ZIP readiness, and checkpoint reload under a 20-minute guard. Peak reserved VRAM must stay within 70% of the card. |
| Training | One queued fold at a time | One queued fold at a time | Each worker uses one main CPU thread and one prefetch thread. Worker logs stream continuously with a status heartbeat at least every 45 seconds. Validation time is projected from the actual number of tiles. Use the per-card probe estimate for scheduling. |
| Package | Idle | Idle | The notebook pauses at a saved validation boundary before the session guard when another block may overrun. The archive packs files from disk and reserves space for the output copy. SegMate can use about 0.87 GiB per paused fold for selected and resume weights. |

For host RAM, budget for up to 1.01 GiB of mapped MRI arrays plus both prefetched batches and checkpoint reloads. Allow several extra GiB for the two PyTorch workers. The longest planned status gap during setup and training is the 45-second worker heartbeat.

The probe estimates actual T4 time for the chosen folds. When two folds run together, the slower fold determines the pair's wall time. One remaining fold uses one T4. Keep the 28,000-update budget across sessions.

New notebook runs use symmetric soft Dice smoothing, which keeps the loss in `[0, 1]` even when an
organ is absent from a crop. The corrected recipe is recorded as `soft_dice_symmetric_smoothing` in
`fit.json`. Start a fresh fold with an empty `RESUME_MANIFEST_SHA256` to use the corrected loss.
Continue a paused fold with the notebook build that produced its checkpoint.

## Resume a paused fold

Create a continuation dataset from the latest results ZIP for that shard. Replace the example model name with `unet`, `attention_unet`, or `segmate`.

```bash
python -m phase2.kaggle_session /path/to/results.zip /path/to/phase2-amos-mri-segmate-resume.zip
```

Upload the continuation ZIP as a private Kaggle dataset, attach it with the same MRI cache, and set `RESUME_MANIFEST_SHA256` to the printed digest. Set `MODE = "train"` and include the paused fold IDs. Check for `Restored fold` in the worker log. Use separate continuation inputs for independent shards.

## Regenerate the notebooks

Run these commands from the project root.

```bash
python -m phase2.kaggle_data --dataset amos-mri --cache data/.phase2-cache/amos-mri \
  --output data/.downloads/phase2-amos-mri-cache.zip
python scripts/build_kaggle_phase2.py --dataset amos-mri --cache-zip data/.downloads/phase2-amos-mri-cache.zip
python scripts/build_kaggle_phase2.py --dataset amos-mri --cache-zip data/.downloads/phase2-amos-mri-cache.zip --check
```

The export command requires a fresh output path. Rebuild the notebooks when the verified input manifest or training code changes.
