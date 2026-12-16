# Attention Gated Networks <br /> (Image Classification & Segmentation)

Pytorch implementation of attention gates used in U-Net and VGG-16 models. The framework can be utilised in both medical image classification and segmentation tasks. 

<p align="center">
    <img src="figures/figure1.png" width="640"> <br />
    <em> The schematics of the proposed Attention-Gated Sononet</em>
</p>

<p align="center">
    <img src="figures/figure2.jpg" width="640"> <br />
    <em> The schematics of the proposed additive attention gate</em>
</p>

### References:

1) "Attention-Gated Networks for Improving Ultrasound Scan Plane Detection", MIDL'18, Amsterdam <br />
[Conference Paper](https://openreview.net/pdf?id=BJtn7-3sM) <br />
[Conference Poster](https://www.doc.ic.ac.uk/~oo2113/posters/MIDL2018_poster_Jo.pdf)

2) "Attention U-Net: Learning Where to Look for the Pancreas", MIDL'18, Amsterdam <br />
[Conference Paper](https://openreview.net/pdf?id=Skft7cijM) <br />
[Conference Poster](https://www.doc.ic.ac.uk/~oo2113/posters/MIDL2018_poster.pdf)

### Installation
pip install --process-dependency-links -e .


## Phase 2 quickstart

For NIH training on Kaggle, use the three model notebooks in the [Phase 2 Step 3 Kaggle guide](research/notebooks/phase2_step3/README.md).

For AMOS22-MRI, use the U-Net, Attention U-Net, and SegMate notebooks in the [Phase 2 Step 5 Kaggle guide](research/notebooks/phase2_step5/README.md).

Use the private GitHub repository's `curr` branch. The workflow is tested with Python 3.10 on Linux. It uses the benchmarks and held-out evaluation defined in the [research plan](research/attention-unet-research-plan.md).

```bash
git clone --branch curr https://github.com/tantanpbc/attention_unet.git
cd attention_unet
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements-phase2.txt
python scripts/bootstrap_models.py
python -m phase2.smoke
```

For CPU-only smoke tests, use `https://download.pytorch.org/whl/cpu` for the PyTorch installation. Run `python -m phase2.smoke --device cuda:0` for a synthetic GPU check on an allocated device. The bootstrap command checks the pinned commits and reuses verified clones.

### Stage and prepare the datasets

Use a data filesystem with room for the downloads, extracted images and masks, and the prepared caches. Set `--data-root` on the staging command to use a shared or external dataset directory.

| Dataset | Staged directory | Source and contents |
|---|---|---|
| NIH Pancreas-CT v2 | `data/Pancreas-CT-v2/{images,masks}/<case-id>/` | The 80 Phase 1 CT series and corresponding DICOM SEG files. Obtain CT using the [TCIA release](https://www.cancerimagingarchive.net/collection/pancreas-ct/) and match each case to the [DICOM SEG release](https://zenodo.org/records/12130276). |
| AMOS22 | `data/AMOS22/` | [Official 24.2 GB release](https://zenodo.org/records/7262581) and its metadata CSV, with labeled CT and MRI cases in the original release folders. |
| WORD | `data/WORD/{imagesTs,labelsTs}/` | The 30 official CT test pairs from the [WORD release](https://github.com/HiLab-git/WORD#dataset). The script uses `7z` to extract CT from the publisher's image archive. |

Stage the NIH series and referenced DICOM SEG pairs in the layout above, or point to an authorized shared copy. Dataset verification and download commands are idempotent.

```bash
python scripts/prepare_datasets.py nih --verify-only
python scripts/prepare_datasets.py amos22
python scripts/prepare_datasets.py word
```

If the AMOS publisher denies server access, place the official `amos22.zip` and `labeled_data_meta_0000_0599.csv` in `data/.downloads/` and run the AMOS staging command again. It verifies both files against the published checksums before extracting the labeled cases.

```bash
python -m phase2.data prepare --dataset nih --data-root data/Pancreas-CT-v2 --output-dir data/.phase2-cache/nih --workers 4
python -m phase2.data prepare --dataset amos-ct --data-root data/AMOS22 --output-dir data/.phase2-cache/amos-ct --workers 4
python -m phase2.data prepare --dataset amos-mri --data-root data/AMOS22 --output-dir data/.phase2-cache/amos-mri --workers 4
python -m phase2.data prepare --dataset word --data-root data/WORD --output-dir data/.phase2-cache/word --workers 4
```

Preparation records the label map, geometry, case-file hashes, and splits in `manifest.json`. The NIH folds come from the committed Phase 1 manifest. AMOS22-MRI preparation caches the normalized 2 mm volumes and remapped masks, and the training loader applies the seeded crop and augmentation to each patch. WORD preparation builds the final test manifest.

Teammates with `phase2-amos-mri-normalized.zip` can extract it into a cache root with an empty AMOS22-MRI destination. The archive includes setup instructions and a loader patch for the base checkout. Use the current cache loader with the exported files.

### Load the frozen NIH references and launch a fit

Obtain an authorized copy of the Phase 1 ablation 1 archive, with the original `fits/` directory layout. Import the two reference models' five fold checkpoints using the tracked hashes.

```bash
python -m phase2.reference --archive /path/to/phase1-ablation01-run
CUDA_VISIBLE_DEVICES=0 python -m phase2 train --dataset nih --model mednext --fold 0
```

Choose an idle GPU. Run one fit per GPU and keep within the four-GPU project cap. The same training command resumes at the last saved validation check. Model keys are `unet`, `attention_unet`, `mednext`, `segmate`, and `swin_unetr`. Each fit logs its config and selected checkpoint under `runs/phase2/`. SegMate samples a center slice from each training crop and reconstructs volumes from adjacent-slice predictions.

The native 3D `retina_unet` model uses a fixed spherical difference-of-Gaussians filter and two learned branches in the second encoder block. It retains the original spatial gates and four-scale prediction fusion. Build it with the Phase 2 training command below or with the legacy 3D network registry key `retina_unet`.

```bash
CUDA_VISIBLE_DEVICES=0 python -m phase2 train --dataset nih --model retina_unet --fold 0
```

The model accepts weight state dictionaries from the archived NIH experiment. The command uses the general Phase 2 fit pipeline. The archived NIH benchmark used the Phase 1 training runner. [Implementation](models/networks/retina_unet.py)

After the 40 new fits complete, freeze the 50 selected NIH and AMOS22-MRI checkpoints, including the ten reused Phase 1 references. The release verifies fit records and checkpoint hashes. Run each Step 6 scoring command once per dataset, then run WORD as the final held-out evaluation using each model's five frozen NIH checkpoints.

```bash
python -m phase2 freeze
python -m phase2 score --dataset nih
python -m phase2 score --dataset amos-mri
python -m phase2 score --dataset word
```

Global options `--cache-root`, `--run-root`, `--weights-root`, `--third-party-root`, and `--device` go before the subcommand. See the [preparation plan](research/preparation_plan.md) for the setup scope.
