# MCANet: Multi-Center Contrastive Alignment Network for Cross-Domain Polyp Segmentation

## 1. Overview

MCANet addresses cross-domain polyp segmentation through multi-center contrastive alignment and reliability-guided target prediction refinement.

## 2. Qualitative Results

Qualitative comparison figures are provided in [Results.zip](Results.zip).

- `ETIS-Larib.pdf` shows examples of adaptation from ETIS-Larib to EndoScene and Kvasir-SEG.
- `EndoTect.pdf` shows examples of adaptation from EndoTect to EndoScene and Kvasir-SEG.

## 3. Code

The currently available code includes the following standalone examples:

- [Source-to-Target Color Transfer (SCT)](mcanet/sct_color_transfer.py): CPU-based Lab color-statistics transfer for source and target CHW RGB arrays in [0, 255].
- [Source-supervised training example](mcanet/train_source.py): a labeled-source training loop using a caller-provided segmentation model, data loader, optimizer and loss. For new runs, the example optionally loads a preceding stage checkpoint and saves the final model as `LATEST.pth`.

The examples use NumPy, OpenCV and the PyTorch training interface.
Dependencies are listed in [`mcanet/requirements.txt`](mcanet/requirements.txt).

## 4. License

The code is available for non-commercial research and educational use. Commercial use requires prior written permission. See [LICENSE](mcanet/LICENSE) for the terms.
