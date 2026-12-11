# Phase 2 repository preparation

This plan prepares the private `curr` branch for a teammate to set up from a clean checkout. The experiment sequence and protocols are recorded in the [master research plan](attention-unet-research-plan.md).

1. **Stage official datasets.** Verify the existing NIH Pancreas-CT v2 DICOM and DICOM SEG pairs and reuse the frozen 80-case folds. Stage AMOS22 CT and MRI from the official archive and metadata. Stage the 30 official WORD test pairs for the final evaluation. Record provenance and check archive integrity, case IDs, and image–mask geometry.
2. **Port the data path and runner.** Use configurable roots for data, caches, weights, and outputs. Retain the Phase 1 CT recipe. Implement per-volume MRI normalization using image intensities, 2 mm resampling, and class remapping with nearest-neighbor mask interpolation.
3. **Pin the model code.** Clone MedNeXt v1-S, SegMate with EfficientNetV2-M, and MONAI into `third_party/` at recorded revisions. Use the two released U-Net architectures and verify the ten Phase 1 NIH references by checksum. Use randomly initialized weights for the new fits.
4. **Pin dependencies and configs.** Record the Python, PyTorch/CUDA, and library versions, dataset folds, model options, and training and evaluation settings. Keep large artifacts in shared or local storage.
5. **Verify the quickstart.** Check imports, synthetic CT and MRI data paths, output shapes, a synthetic training step, checkpoint recovery, and inference. Document the setup and smoke commands in the README.

Preparation covers setup and smoke verification. Full fits and final WORD scoring follow the master plan.

## Preparation status

- [x] Verify NIH and prepare its 80 cases. The cache files match the Phase 1 archive byte for byte.
- [x] Stage and verify the 30 official WORD test pairs and the publisher's label map.
- [x] Clone and verify the three pinned external model sources. Verify all ten frozen NIH reference checkpoints.
- [x] Add the input loaders, MRI normalization, configs, runner, dependency setup, and quickstart.
- [x] Verify the clean CPU environment, model output shapes, synthetic checkpoint recovery, and one synthetic GPU update per model at the planned crop and batch size. MedNeXt uses upstream activation checkpointing to fit the batch on an A5000.
- [ ] Stage and verify AMOS22. The official Zenodo endpoint returns HTTP 403 from this server. The loader passed synthetic checks. Real AMOS validation requires the publisher's archive and metadata.

For AMOS recovery, put the verified release's `amos22.zip` and `labeled_data_meta_0000_0599.csv` in `data/.downloads/`, then run `python scripts/prepare_datasets.py amos22`. The staging command checks the published digests. [Official AMOS22 release](https://zenodo.org/records/7262581)
