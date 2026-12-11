# NIH baseline results for Phase 2 Step 3

Use the model folders to collect each teammate’s [Kaggle notebook](../notebooks/phase2_step3/README.md) outputs. Keep the selected checkpoint and its original SHA256 paired with its fold record. The Phase 1 U-Net and Attention U-Net references remain in the Phase 1 checkpoint archive.

| Model | Result folder | Fold IDs to complete |
|---|---|---|
| MedNeXt v1-S | [mednext](mednext/) | 0, 1, 2, 3, 4 |
| SegMate EfficientNetV2-M | [segmate](segmate/) | 0, 1, 2, 3, 4 |
| Swin UNETR | [swin_unetr](swin_unetr/) | 0, 1, 2, 3, 4 |

## Handoff

1. Save the downloaded ZIP in the assigned model folder with a unique name, for example `folds-0-1-session-01-results.zip`. Keep a local or shared archive of weights and logs and use the model folder for reviewable summaries.
2. For each completed fold, retain `complete.json`, `fit.json`, `summary.json` and `validation.csv` alongside the selected checkpoint hash. Record the responsible teammate and the notebook run link in the model folder.
3. To assemble the server’s Phase 2 run root, copy the completed `runs/nih/<model>/fold-<id>/` from the ZIP into `runs/phase2/nih/<model>/fold-<id>/`. Check `complete.json` and verify its selected checkpoint SHA256 before copying. Resolve duplicate records for a model and fold before merging. Keep partial checkpoints in the continuation archive.
4. Once the 15 new NIH fits are complete, reconcile them with the ten existing Phase 1 NIH checkpoints for the planned release. Step 6 scores the held-out sets after the NIH and AMOS release is frozen.

## Collection checklist

- [ ] Assign each model and fold to one teammate or session queue.
- [ ] Collect and verify the five MedNeXt fold records.
- [ ] Collect and verify the five SegMate fold records.
- [ ] Collect and verify the five Swin UNETR fold records.
- [ ] Reconcile all 15 selected checkpoint hashes with the frozen NIH folds and ten reference checkpoints.
