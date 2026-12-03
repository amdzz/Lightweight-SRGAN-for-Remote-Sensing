# Lightweight-SRGAN-for-Remote-Sensing

4x single-image super-resolution for Sentinel-2 satellite imagery, built with Depthwise-Separable Convolutions and Coordinate Attention trained on cross-sensor `SEN2NAIPv2` data.

## Visual Comparison (4x Super-Resolution)

<table>
  <tr>
    <th width="50%">Before — Sentinel-2 LR Input</th>
    <th width="50%">After — Lightweight SRGAN (4x SR)</th>
  </tr>
  <tr>
    <td align="center">
      <img src="resource/out%201.png" alt="Before: Sentinel-2 Low-Resolution Input" width="100%" />
    </td>
    <td align="center">
      <img src="resource/out%202.png" alt="After: Lightweight SRGAN 4x Super-Resolution Output" width="100%" />
    </td>
  </tr>
</table>

---

## Architecture & Benchmark Summary

Metrics below are from the 50-epoch `SEN2NAIPv2` experiment (`4,500`-sample deterministic subset: `3,600` train / `450` val / `450` test, `64x64` LR -> `256x256` HR) :

| Component / Split | Metric | Result |
| :--- | :--- | :--- |
| **Generator** (`1x3x64x64` input) | Parameters / Complexity (`thop`) | `0.51 M` (`512,963`) / `4.79 G` |
| **Discriminator** (`1x3x256x256` input) | Parameters / Complexity (`thop`) | `1.14 M` (`1,139,713`) / `0.86 G` |
| **Inference Speed** (`24x3x64x64` batch, CUDA) | Latency / Throughput | `121.62 ± 0.84 ms` / `8.22 FPS` |
| **Validation Set** (`450` samples) | PSNR / SSIM | `30.413 dB` / `0.701` |
| **Test Set** (`450` samples) | PSNR / SSIM | `29.9677 dB` / `0.6918` |
| **Test Set** (`450` samples) | LPIPS (`alex`) / PI / NIQE | `0.2524` / `6.2509` / `6.1273` |

---

## Repository Structure

```text
.
├── configs/
│   └── sen2naip.yaml           # Dataset, model, loss, training, and inference defaults
├── src/
│   ├── datasets/
│   │   ├── __init__.py
│   │   └── sen2naip_dataset.py # SEN2NAIPDataset (rasterio + histogram matching)
│   ├── models/
│   │   ├── __init__.py
│   │   ├── generator.py        # DSConv, CoordAtt, ResBlock, Generator
│   │   └── discriminator.py    # SeparableConvBlock, Discriminator
│   ├── data_setup.py           # SEN2NAIPv2 download, deterministic splits, DataLoaders
│   ├── engine.py               # pretrain(), train_one_epoch(), validate(), evaluate(), checkpoints
│   ├── losses.py               # PerceptualLoss (VGG19), L1, BCEWithLogits
│   ├── metrics.py              # PSNR, SSIM, LPIPS, PI, NIQE
│   ├── utils.py                # Sanity checks, model summaries, prediction visualization
│   └── inference.py            # Sliding-window GeoTIFF SR, bbox evaluation, latency profiling
├── train.py                    # Headless CLI training and evaluation entrypoint
├── run_SEN2NAIP.ipynb          # Thin driver notebook importing from src/ and train.py
├── requirements.txt
├── checkpoints/                # Saved epoch checkpoints (gitignored)
└── saved_weights/              # Final exported weights (gitignored)
```

---

## Installation

```bash
git clone <your-repo-url>
cd <repo-folder>
pip install -r requirements.txt
```

---

## Usage

### 1. Headless Training (`train.py`)

Run full pretraining, adversarial training, final weight export, and validation/test evaluation using [configs/sen2naip.yaml](configs/sen2naip.yaml):

```bash
python train.py --config configs/sen2naip.yaml
```

Common CLI options:

```bash
# Resume GAN training from a saved checkpoint up to epoch 50
python train.py --config configs/sen2naip.yaml --resume ./checkpoints/epoch_25.pth --epochs 50

# Skip pretraining and load existing pretrained generator weights
python train.py --config configs/sen2naip.yaml --skip-pretrain

# Run evaluation only (PSNR, SSIM, LPIPS, PI, NIQE) on saved weights
python train.py --config configs/sen2naip.yaml --eval-only --weights ./saved_weight/generator_final.pth
```


### 2. GeoTIFF Inference in Python

```python
import torch
from src.models import Generator
from src.inference import inference_full_image

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
generator = Generator().to(device)
generator.load_state_dict(torch.load("saved_weight/generator_final.pth", map_location=device))

sr_tensor = inference_full_image(
    generator,
    lr_image_path="path/to/sentinel2_lr.tif",
    output_path="path/to/sentinel2_sr_4x.tif",
    patch_size=64,
    stride=48,
    scale=4,
)
```

---

## Key Configuration ([configs/sen2naip.yaml](configs/sen2naip.yaml))

| Section | Defaults |
| :--- | :--- |
| **Dataset** | `subset_size: 4500`, `random_seed: 42`, `lr_patch_size: 64`, `scale: 4`, `80/10/10` split |
| **Model** | `base_channels: 64`, `n_residual_blocks: 16`, `in_channels: 3`, `out_channels: 3` |
| **Pretrain** | `20` epochs, `Adam (lr=2e-4)`, `ReduceLROnPlateau (factor=0.5, patience=5)` |
| **GAN Train** | `25` epochs (`checkpoint_interval: 5`), `Adam (lr=1e-4)`, `ReduceLROnPlateau (factor=0.1, patience=3)` |
| **Loss Weights** | `lambda_content: 0.1`, `lambda_perceptual: 1.0`, `lambda_adv: 0.001` |
