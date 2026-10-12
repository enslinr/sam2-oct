# Semantic SAM 2 for OCT Retinal Layer Segmentation

Code for my MSc (Artificial Intelligence) research report at the University of the
Witwatersrand. It adapts Meta's **Segment Anything Model 2 (SAM 2)** into a
**semantic (multi-class) segmentation** model for **retinal Optical Coherence
Tomography (OCT)** B-scans, and contains the training, inference, and analysis
code used to produce the results in the thesis.

> **Attribution.** This repository is a fork of and builds directly on
> [facebookresearch/sam2](https://github.com/facebookresearch/sam2) (Apache-2.0).
> The upstream SAM 2 core (`sam2/`, `training/`, `tools/`) is largely unchanged;
> the OCT/thesis contributions live in `semantic_sam2/`, `training_runs/`, and
> `report_data_generation/`. The original SAM 2 README is preserved as
> [`README_SAM2.md`](./README_SAM2.md).

> ℹ️ **Placeholders to fill in:** thesis title, author name, supervisor, year, and
> the citation block at the bottom are marked with `<...>` — replace them before
> publishing.

---

## What's in here

The thesis extends SAM 2 in a few directions, each of which has its own code:

| Area | Location | What it does |
| --- | --- | --- |
| **Semantic SAM 2 model** | [`semantic_sam2/`](./semantic_sam2/) | A semantic mask decoder (one mask token per retinal-layer class) built on top of the frozen/finetuned SAM 2 image encoder, plus adapters, a builder, training utilities, and a W&B wrapper. |
| **Prompt-based training** | [`training_runs/MGU_with_prompt_training/`](./training_runs/MGU_with_prompt_training/) | Training and evaluation with point / rough-mask prompts, and scripts to measure how much prompts improve segmentation. |
| **Memory propagation** | [`training_runs/memory/`](./training_runs/memory/) | Uses SAM 2's streaming memory to propagate segmentation across consecutive B-scans in a volume (volumetric OCT). |
| **Combined multi-dataset training** | [`training_runs/Combined/`](./training_runs/Combined/) | Training a single model across several OCT datasets using different class-mapping schemes (`my_mapping`, `uniOCTseg_mapping`). |
| **Per-disease / final runs** | [`training_runs/final_runs/`](./training_runs/final_runs/), [`training_runs/NR206/`](./training_runs/NR206/), [`training_runs/Disease/`](./training_runs/Disease/) | Final and ablation training runs per dataset (DME, Glaucoma, NR206), aspect-ratio (pad vs. stretch), DCE, and LoRA experiments. |
| **Report analysis** | [`report_data_generation/`](./report_data_generation/) | Mask-token ablation studies and memory analysis used to generate figures/tables for the report. |
| **Trained-model configs + metrics** | [`checkpoints/trained_checkpoints/`](./checkpoints/trained_checkpoints/) | The run config scripts and per-class / per-dataset evaluation CSVs for the trained models (weights themselves are not included — see below). |

`training_runs/superseded/` holds earlier, replaced iterations and is kept only for
provenance.

## Installation

Requires `python>=3.10`, a CUDA-capable GPU, and `torch>=2.5.1`. Windows users:
WSL2 (Ubuntu) is recommended by upstream.

```bash
git clone <this-repo-url> && cd sam2-oct

# Create the environment (example with conda)
conda create -n new_pytorch_env python=3.12
conda activate new_pytorch_env

# Install PyTorch (pick the wheel matching your CUDA; see requirements.txt)
pip install -r requirements.txt

# Install the SAM 2 package (editable)
pip install -e .
```

See [`INSTALL.md`](./INSTALL.md) for upstream installation FAQs (CUDA extension
build issues, etc.).

## Download base SAM 2 checkpoints

The thesis models finetune the SAM 2.1 Hiera base+ / large backbones. Download the
official Meta checkpoints into `checkpoints/`:

```bash
cd checkpoints && ./download_ckpts.sh && cd ..
```

or individually (SAM 2.1):

- [sam2.1_hiera_base_plus.pt](https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_base_plus.pt)
- [sam2.1_hiera_large.pt](https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt)

Model weights (`*.pt`) are **git-ignored** and not stored in this repo.

## Trained thesis weights

The finetuned checkpoints from the thesis are **not distributed in this repo** (to
keep it lightweight). What *is* included, under
[`checkpoints/trained_checkpoints/`](./checkpoints/trained_checkpoints/), is:

- the exact **run configuration script** for each trained model, and
- the **evaluation result tables** (per-class IoU/Dice, per-dataset summaries).

<!-- TODO: if/when you publish the trained weights (e.g. Hugging Face or Zenodo),
     add the download links and a short mapping of file -> experiment here. -->

## Datasets

The OCT datasets used in the thesis (e.g. NR206, DME, Glaucoma, AMD/A2A-SDOCT,
HCMS, OCTA500) are **not redistributed here** — they are governed by their own
licenses and access terms. Rendered OCT scans (result galleries, dataset examples,
qualitative figures) are also **not committed**; the scripts under
`training_runs/` and `report_data_generation/` regenerate them locally once you
point them at the data.

## Running the code

Most scripts resolve the project root by walking up to the `this_is_root.txt`
marker (see any `setup_imports.py`), so they can be run from their own folders.

Paths and switches are set at the top of each script. Look for:

- `RUN_ON_WITS_CLUSTER` — toggles between the Wits compute-cluster layout and a
  local layout.
- `SAVE_PATH` / `DATASETS_PATH` / `VOLUME_ROOT` / `BASE_CHECKPOINT` — **edit these
  to match your machine.** They are set to placeholder roots (`/path/to/sam2-oct`
  for this repo/outputs, `/path/to/datasets/OCT` for the OCT data) that do not
  exist on your system — point them at your own locations.
- `USE_WANDB` — set to `False` to run without Weights & Biases. If you enable it,
  provide your own key via a `WANDB_API_KEY` environment variable (e.g. a local
  `.env` file, which is git-ignored) — do **not** commit keys.

Example:

```bash
conda activate new_pytorch_env
cd training_runs/MGU_with_prompt_training
python train_sam2_with_prompt_training.py   # after editing the paths at the top
```

## License

This project inherits the **Apache-2.0** license of SAM 2 — see [`LICENSE`](./LICENSE).
Original SAM 2 code is © Meta Platforms, Inc. and affiliates. Thesis contributions
in this repository are released under the same license.

## Citation

If you use this work, please cite the thesis and the underlying SAM 2 paper.

```bibtex
@mastersthesis{<citekey>,
  title  = {ADAPTING THE SEGMENT ANYTHINGMODEL (SAM) FOR RETINAL OCT LAYER SEGMENTATION},
  author = {Enslin Roux},
  school = {University of the Witwatersrand},
  year   = {2026},
}

@article{ravi2024sam2,
  title   = {SAM 2: Segment Anything in Images and Videos},
  author  = {Ravi, Nikhila and Gabeur, Valentin and Hu, Yuan-Ting and Hu, Ronghang and Ryali, Chaitanya and Ma, Tengyu and Khedr, Haitham and R{\"a}dle, Roman and Rolland, Chloe and Gustafson, Laura and Mintun, Eric and Pan, Junting and Alwala, Kalyan Vasudev and Carion, Nicolas and Wu, Chao-Yuan and Girshick, Ross and Doll{\'a}r, Piotr and Feichtenhofer, Christoph},
  journal = {arXiv preprint arXiv:2408.00714},
  year    = {2024}
}
```
