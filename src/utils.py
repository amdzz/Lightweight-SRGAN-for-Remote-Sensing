import random

import numpy as np
import matplotlib.pyplot as plt
import torch
from torchsummary import summary


def show_lr_sr_hr(lr, sr, hr, idx=0):
    """
    Plots the LR, SR, and HR images for one sample side by side.

    Args:
        lr, sr, hr: torch tensors in [-1, 1], shape (B, C, H, W).
        idx: which sample in the batch to display.
    """
    lr_img = lr[idx].detach().cpu().numpy().transpose(1, 2, 0)
    sr_img = sr[idx].detach().cpu().numpy().transpose(1, 2, 0)
    hr_img = hr[idx].detach().cpu().numpy().transpose(1, 2, 0)

    # Convert [-1, 1] -> [0, 1] for imshow
    lr_img = (lr_img + 1) / 2
    sr_img = (sr_img + 1) / 2
    hr_img = (hr_img + 1) / 2

    fig, ax = plt.subplots(1, 3, figsize=(15, 5))
    ax[0].imshow(lr_img)
    ax[0].set_title("Low-Resolution (LR)")
    ax[0].axis("off")

    ax[1].imshow(sr_img)
    ax[1].set_title("Super-Resolution (SR)")
    ax[1].axis("off")

    ax[2].imshow(hr_img)
    ax[2].set_title("High-Resolution (HR)")
    ax[2].axis("off")

    plt.show()


def sanity_check(loader):
    """
    Pulls one batch from a DataLoader, prints its shapes/value ranges, and
    plots the first LR/HR pair (mirrors the "Sanity Check" section).

    Args:
        loader: a DataLoader yielding (lr_imgs, hr_imgs) tensors in [-1, 1].
    """
    print("Pulling one batch from loader...")
    lr, hr = next(iter(loader))

    print(f"LR batch shape: {lr.shape}")
    print(f"HR batch shape: {hr.shape}")
    print(f"LR data range: {lr.min():.2f} to {lr.max():.2f}")
    print(f"HR data range: {hr.min():.2f} to {hr.max():.2f}")

    # Denorm from [-1, 1] to [0, 1]
    lr_img = (lr[0].numpy() + 1.0) / 2.0
    hr_img = (hr[0].numpy() + 1.0) / 2.0

    # (C, H, W) -> (H, W, C) for plotting
    lr_img = np.transpose(lr_img, (1, 2, 0))
    hr_img = np.transpose(hr_img, (1, 2, 0))

    fig, ax = plt.subplots(1, 2, figsize=(10, 5))
    ax[0].imshow(lr_img)
    ax[0].set_title("LR Patch (Train Aug)")
    ax[1].imshow(hr_img)
    ax[1].set_title("HR Patch (Train Aug)")
    plt.show()


def print_model_summary(model, input_size, name="Model"):
    """
    Prints a torchsummary summary for a model (mirrors the "Summary"
    section, run once for the Generator and once for the Discriminator).

    Args:
        model: the model to summarize (must already be on the target device).
        input_size: tuple, e.g. (3, 64, 64) for the generator,
            (3, 256, 256) for the discriminator.
        name: label printed above the summary.
    """
    print(f"=== {name} ===")
    summary(model, input_size)


def visualize_predictions(generator, loader, device, n_samples=5,
                            n_batches=1, random_batches=False):
    """
    Runs the generator on one or more batches from `loader` and displays
    LR/SR/HR triplets for each sample using `show_lr_sr_hr` (mirrors the
    prediction-visualization blocks in the "Validation Loop" section).

    Args:
        generator: trained Generator model.
        loader: DataLoader yielding (lr_imgs, hr_imgs).
        device: torch device.
        n_samples: max number of samples to display per batch.
        n_batches: how many batches to visualize.
        random_batches: if True, picks `n_batches` random batches from the
            loader (mirrors the "random sample_batches" blocks used for the
            val/test set). If False, uses the first `n_batches` batches.
    """
    generator.eval()

    total_batches = len(loader)
    n_batches = min(n_batches, total_batches)

    if random_batches:
        chosen = set(random.sample(range(total_batches), n_batches))
    else:
        chosen = set(range(n_batches))

    with torch.no_grad():
        for batch_idx, (lr_imgs, hr_imgs) in enumerate(loader):
            if batch_idx not in chosen:
                continue

            lr_imgs = lr_imgs.to(device)
            hr_imgs = hr_imgs.to(device)
            sr_imgs = generator(lr_imgs)

            for i in range(min(n_samples, lr_imgs.size(0))):
                show_lr_sr_hr(lr_imgs, sr_imgs, hr_imgs, idx=i)

            if not random_batches and batch_idx + 1 >= n_batches:
                break
