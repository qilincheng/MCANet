# MCANet: Multi-Center Contrastive Alignment Network for Cross-Domain Polyp Segmentation

## 1. Preface

This repository provides implementation components and qualitative comparison results for MCANet, a framework for unsupervised cross-domain polyp segmentation.

## 2. Overview

MCANet combines source-to-target color transfer, multi-center contrastive alignment, and reliability-guided target prediction refinement.

### 2.1. Qualitative Results

Qualitative comparison figures are provided in [Results.zip](Results.zip).

- `ETIS-Larib.pdf` shows examples of adaptation from ETIS-Larib to EndoScene and Kvasir-SEG.
- `EndoTect.pdf` shows examples of adaptation from EndoTect to EndoScene and Kvasir-SEG.

## 3. Implementation Components

### 3.1. Environment

The provided code uses NumPy, OpenCV and PyTorch. Install its dependencies with:

```bash
pip install -r mcanet/requirements.txt
```

### 3.2. Code Organization

- [`mcanet/lib/blocks.py`](mcanet/lib/blocks.py): basic convolution, batch normalization and ReLU building block.
- [`mcanet/utils/sct_color_transfer.py`](mcanet/utils/sct_color_transfer.py): CPU-based Lab color-statistics transfer for CHW RGB arrays in [0, 255].
- [`mcanet/utils/mask_overlap.py`](mcanet/utils/mask_overlap.py): per-image binary Dice diagnostic.
- [`mcanet/train_source.py`](mcanet/train_source.py): a source-supervised training example using a caller-provided model, data loader, optimizer and loss. For new runs, the example optionally loads a preceding stage checkpoint and saves the final model as `LATEST.pth`.

## 4. Server Training Workflow

The following commands document the stage sequence of the server-side project. Run them from the corresponding server project checkout with its configured datasets and environment. They are workflow references, not commands for the standalone code components in this repository.

### 4.1. Transfer Tasks

| Task | Source | Target |
| --- | --- | --- |
| E2C | ETIS-Larib | EndoScene |
| E2K | ETIS-Larib | Kvasir-SEG |
| T2C | EndoTect | EndoScene |
| T2K | EndoTect | Kvasir-SEG |

### 4.2. Training

The original project uses `run.sh` to launch the three stages. For example, the following commands launch the individual stages for ETIS-Larib to EndoScene:

```bash
GPU=0 TASK=E2C STAGE=stage1 bash run.sh
GPU=0 TASK=E2C STAGE=stage2 bash run.sh
GPU=0 TASK=E2C STAGE=stage3 bash run.sh
```

- Stage I: SCT-based source pretraining.
- Stage II: multi-center feature alignment.
- Stage III: target self-training and prediction refinement.

The stages are launched together in the server project with:

```bash
GPU=0 TASK=E2C STAGE=all bash run.sh
```

Change `TASK` to select another source/target pair and configure `DATA_ROOT` for the dataset location, as required by the server project.

## 5. License

The code is available for non-commercial research and educational use. Commercial use requires prior written permission. See [LICENSE](mcanet/LICENSE) for the terms.
