import os

import numpy as np
import torch
from tqdm import tqdm

from .metrics import psnr, ssim


def pretrain(generator, train_loader, val_loader, criterion, optimizer,
              scheduler, device, epochs=20, save_path="generator_pretrained.pth"):
    """
    Pixel-loss pretraining for the generator (mirrors the "Pretrain" section).

    Args:
        generator: the Generator model.
        train_loader, val_loader: DataLoaders yielding (lr_imgs, hr_imgs).
        criterion: pixel-wise loss, e.g. nn.L1Loss().
        optimizer: optimizer for the generator (e.g. Adam).
        scheduler: LR scheduler stepped on avg val loss (e.g. ReduceLROnPlateau).
        device: torch device.
        epochs: number of pretraining epochs.
        save_path: where to save the pretrained generator weights.
            Pass None to skip saving.

    Returns:
        The generator (trained in-place; also returned for convenience).
    """
    for epoch in range(epochs):
        generator.train()
        train_losses = []
        pbar = tqdm(train_loader, desc=f"Pre-train Epoch [{epoch + 1}/{epochs}]")

        for lr_imgs, hr_imgs in pbar:
            lr_imgs = lr_imgs.to(device)
            hr_imgs = hr_imgs.to(device)

            optimizer.zero_grad()
            sr_imgs = generator(lr_imgs)
            loss_pixel = criterion(sr_imgs, hr_imgs)
            loss_pixel.backward()
            optimizer.step()

            train_losses.append(loss_pixel.item())
            pbar.set_postfix({
                "L1_Loss": f"{np.mean(train_losses):.4f}",
                "LR": optimizer.param_groups[0]["lr"],
            })

        # --- Validation ---
        generator.eval()
        val_losses = []
        with torch.no_grad():
            for lr_imgs, hr_imgs in val_loader:
                lr_imgs = lr_imgs.to(device)
                hr_imgs = hr_imgs.to(device)

                sr_imgs = generator(lr_imgs)
                val_loss = criterion(sr_imgs, hr_imgs)
                val_losses.append(val_loss.item())

        avg_val_loss = np.mean(val_losses)
        print(f"Epoch {epoch + 1} done. Avg Val L1 Loss: {avg_val_loss:.4f}")

        scheduler.step(avg_val_loss)

    if save_path is not None:
        save_dir = os.path.dirname(save_path)
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
        torch.save(generator.state_dict(), save_path)
        print(f"Pre-training finished. Saved generator weights to {save_path}")

    return generator


def train_one_epoch(generator, discriminator, train_loader,
                     g_optimizer, d_optimizer,
                     content_criterion, perceptual_loss_fn, adversarial_criterion,
                     lambda_content, lambda_perceptual, lambda_adv,
                     device, epoch=None, num_epochs=None):
    """
    Runs a single epoch of adversarial training (mirrors the per-epoch
    training phase of the "Train Loop" / "CKPT LOOP" sections).

    Returns:
        (avg_g_loss, avg_d_loss) for this epoch.
    """
    generator.train()
    discriminator.train()

    desc = "Training"
    if epoch is not None and num_epochs is not None:
        desc = f"Epoch [{epoch + 1}/{num_epochs}]"

    loop = tqdm(train_loader, desc=desc)
    g_losses, d_losses = [], []

    for lr_imgs, hr_imgs in loop:
        lr_imgs = lr_imgs.to(device)
        hr_imgs = hr_imgs.to(device)

        # ---------------------
        #  Train Discriminator
        # ---------------------
        d_optimizer.zero_grad()
        sr_imgs = generator(lr_imgs)

        real_labels = torch.ones(hr_imgs.size(0), 1, device=device)
        fake_labels = torch.zeros(hr_imgs.size(0), 1, device=device)

        d_real = discriminator(hr_imgs)
        d_fake = discriminator(sr_imgs.detach())

        loss_d_real = adversarial_criterion(d_real, real_labels)
        loss_d_fake = adversarial_criterion(d_fake, fake_labels)
        d_loss = (loss_d_real + loss_d_fake) / 2

        d_loss.backward()
        d_optimizer.step()

        # ---------------------
        #  Train Generator
        # ---------------------
        g_optimizer.zero_grad()

        sr_imgs = generator(lr_imgs)
        d_fake_for_g = discriminator(sr_imgs)

        adv_loss = adversarial_criterion(d_fake_for_g, real_labels)
        percep_loss = perceptual_loss_fn(sr_imgs, hr_imgs)
        pixel_loss = content_criterion(sr_imgs, hr_imgs)

        g_loss = (
            lambda_perceptual * percep_loss
            + lambda_adv * adv_loss
            + lambda_content * pixel_loss
        )

        g_loss.backward()
        g_optimizer.step()

        g_losses.append(g_loss.item())
        d_losses.append(d_loss.item())
        loop.set_postfix(G_loss=np.mean(g_losses), D_loss=np.mean(d_losses))

    return np.mean(g_losses), np.mean(d_losses)


def validate(generator, val_loader, content_criterion, perceptual_loss_fn,
              device, epoch=None, num_epochs=None):
    """
    Runs the per-epoch validation pass used to drive the LR schedulers
    (mirrors the validation phase inside "Train Loop" / "CKPT LOOP").

    Returns:
        (avg_val_l1_loss, avg_val_perceptual_loss)
    """
    generator.eval()

    val_l1_losses = []
    val_percep_losses = []

    desc = "Validation"
    if epoch is not None and num_epochs is not None:
        desc = f"Validation [{epoch + 1}/{num_epochs}]"

    val_loop = tqdm(val_loader, desc=desc, leave=False)

    with torch.no_grad():
        for lr_imgs, hr_imgs in val_loop:
            lr_imgs = lr_imgs.to(device)
            hr_imgs = hr_imgs.to(device)

            sr_imgs = generator(lr_imgs)

            loss_pixel_val = content_criterion(sr_imgs, hr_imgs)
            val_l1_losses.append(loss_pixel_val.item())

            loss_percep_val = perceptual_loss_fn(sr_imgs, hr_imgs)
            val_percep_losses.append(loss_percep_val.item())

            val_loop.set_postfix(
                Avg_L1=f"{np.mean(val_l1_losses):.4f}",
                Avg_Percep=f"{np.mean(val_percep_losses):.4f}",
            )

    return np.mean(val_l1_losses), np.mean(val_percep_losses)


def evaluate(generator, loader, device):
    """
    Computes average PSNR/SSIM of the generator's output over a DataLoader.

    Used for both the "Validation Loop" and "HASIL TEST SET" sections of the
    original notebook -- call it once with `val_loader` and once with
    `test_loader`.

    Returns:
        (avg_psnr, avg_ssim)
    """
    generator.eval()

    psnr_total = 0.0
    ssim_total = 0.0
    num_batches = 0

    with torch.no_grad():
        for lr_imgs, hr_imgs in loader:
            lr_imgs = lr_imgs.to(device)
            hr_imgs = hr_imgs.to(device)

            sr_imgs = generator(lr_imgs)

            psnr_total += psnr(sr_imgs, hr_imgs)
            ssim_total += ssim(sr_imgs, hr_imgs)
            num_batches += 1

    return psnr_total / num_batches, ssim_total / num_batches


def save_checkpoint(generator, discriminator, g_optimizer, d_optimizer,
                     scheduler_g, scheduler_d, epoch, g_loss, d_loss,
                     checkpoint_dir="./checkpoints"):
    """
    Saves a full training checkpoint (mirrors the "Checkpoint Saving" block
    inside "Train Loop" / "CKPT LOOP").

    Returns:
        The path the checkpoint was saved to.
    """
    os.makedirs(checkpoint_dir, exist_ok=True)
    save_path = os.path.join(checkpoint_dir, f"epoch_{epoch}.pth")

    checkpoint_data = {
        "epoch": epoch,
        "generator_state_dict": generator.state_dict(),
        "discriminator_state_dict": discriminator.state_dict(),
        "g_optimizer_state_dict": g_optimizer.state_dict(),
        "d_optimizer_state_dict": d_optimizer.state_dict(),
        "scheduler_g_state_dict": scheduler_g.state_dict(),
        "scheduler_d_state_dict": scheduler_d.state_dict(),
        "g_loss": g_loss,
        "d_loss": d_loss,
    }

    torch.save(checkpoint_data, save_path)
    print(f"Saved checkpoint to {save_path}")
    return save_path


def load_checkpoint(checkpoint_path, generator, discriminator,
                     g_optimizer, d_optimizer,
                     scheduler_g=None, scheduler_d=None, device="cpu"):
    """
    Loads a checkpoint saved by `save_checkpoint` and restores model,
    optimizer, and (optionally) scheduler states (mirrors the resume logic
    at the top of "CKPT LOOP").

    Not explicitly requested, but included since it's the natural
    counterpart to `save_checkpoint` and was part of the same section --
    remove it if you don't need resume support.

    Returns:
        start_epoch (int): the epoch to resume training from
        (checkpoint['epoch'] + 1), or 1 if no checkpoint was found.
    """
    if not os.path.exists(checkpoint_path):
        print("No checkpoint found, training from scratch.")
        return 1

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

    generator.load_state_dict(checkpoint["generator_state_dict"])
    discriminator.load_state_dict(checkpoint["discriminator_state_dict"])
    g_optimizer.load_state_dict(checkpoint["g_optimizer_state_dict"])
    d_optimizer.load_state_dict(checkpoint["d_optimizer_state_dict"])

    if scheduler_g is not None and scheduler_d is not None:
        try:
            scheduler_g.load_state_dict(checkpoint["scheduler_g_state_dict"])
            scheduler_d.load_state_dict(checkpoint["scheduler_d_state_dict"])
            print("Successfully loaded scheduler states.")
        except KeyError:
            print("Scheduler states not found in checkpoint. Using fresh schedulers.")

    start_epoch = checkpoint["epoch"] + 1
    print(f"Resumed training from epoch {start_epoch}")
    return start_epoch
