"""Headless training and evaluation entrypoint for Lightweight SRGAN on SEN2NAIPv2."""

import argparse
import os
import random

import numpy as np
import torch
import yaml

from src.data_setup import create_dataloaders, create_splits, load_sen2naip_dataset
from src.datasets import SEN2NAIPDataset
from src.engine import (
    evaluate,
    load_checkpoint,
    pretrain,
    save_checkpoint,
    train_one_epoch,
    validate,
)
from src.losses import get_loss_functions
from src.models import Discriminator, Generator


def parse_args():
    """Parses command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Train and evaluate Lightweight SRGAN on SEN2NAIPv2."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/sen2naip.yaml",
        help="Path to the YAML configuration file.",
    )
    parser.add_argument(
        "--local-dir",
        type=str,
        default=".",
        help="Directory to download/load the .taco dataset file.",
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Path to a GAN training checkpoint to resume from.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Optional override for total GAN epochs (train.num_epochs).",
    )
    parser.add_argument(
        "--skip-pretrain",
        action="store_true",
        help="Skip generator pretraining and load pretrained weights if present.",
    )
    parser.add_argument(
        "--eval-only",
        action="store_true",
        help="Skip training and run evaluation using saved generator weights.",
    )
    parser.add_argument(
        "--weights",
        type=str,
        default=None,
        help="Generator state_dict path used with --eval-only.",
    )
    return parser.parse_args()


def load_config(config_path):
    """Loads a YAML configuration file into a dictionary."""
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def set_seed(seed):
    """Sets random seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_adam(params, opt_cfg):
    """Constructs an Adam optimizer from a config dictionary."""
    betas = tuple(opt_cfg.get("betas", [0.9, 0.999]))
    return torch.optim.Adam(params, lr=opt_cfg["lr"], betas=betas)


def build_plateau_scheduler(optimizer, sched_cfg):
    """Constructs a ReduceLROnPlateau scheduler from a config dictionary."""
    return torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode=sched_cfg.get("mode", "min"),
        factor=sched_cfg.get("factor", 0.1),
        patience=sched_cfg.get("patience", 3),
    )


def print_metrics(title, metrics):
    """Pretty-prints evaluation metric dictionaries."""
    print(f"\n--- {title} ---")
    print(f"Average PSNR:  {metrics['psnr']:.4f} dB")
    print(f"Average SSIM:  {metrics['ssim']:.4f}")
    if "lpips" in metrics:
        print(f"Average LPIPS: {metrics['lpips']:.4f}")
        print(f"Average PI:    {metrics['pi']:.4f}")
        print(f"Average NIQE:  {metrics['niqe']:.4f}")


def main():
    args = parse_args()
    cfg = load_config(args.config)

    data_cfg = cfg["dataset"]
    loader_cfg = cfg["dataloader"]
    model_cfg = cfg["model"]
    loss_cfg = cfg["loss"]
    pretrain_cfg = cfg["pretrain"]
    train_cfg = cfg["train"]
    paths_cfg = cfg["paths"]

    set_seed(data_cfg["random_seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 1. Dataset & DataLoaders
    raw_dataset = load_sen2naip_dataset(local_dir=args.local_dir)
    train_ds, val_ds, test_ds = create_splits(
        raw_dataset,
        SEN2NAIPDataset,
        subset_size=data_cfg.get("subset_size"),
        random_seed=data_cfg["random_seed"],
        lr_patch_size=data_cfg["lr_patch_size"],
        scale=data_cfg["scale"],
        train_frac=data_cfg["train_split"],
        val_frac=data_cfg["val_split"],
    )
    train_loader, val_loader, test_loader = create_dataloaders(
        train_ds,
        val_ds,
        test_ds,
        batch_size=loader_cfg["batch_size"],
        num_workers=loader_cfg["num_workers"],
        pin_memory=loader_cfg["pin_memory"],
    )

    # 2. Models
    generator = Generator(
        in_channels=model_cfg["in_channels"],
        out_channels=model_cfg["out_channels"],
        base_channels=model_cfg["base_channels"],
        n_residual_blocks=model_cfg["n_residual_blocks"],
    ).to(device)
    discriminator = Discriminator(
        in_channels=model_cfg["in_channels"],
        base_channels=model_cfg["base_channels"],
    ).to(device)

    saved_weights_dir = paths_cfg["saved_weights_dir"]

    if args.eval_only:
        weights_path = args.weights or os.path.join(
            saved_weights_dir, "generator_final.pth"
        )
        state = torch.load(weights_path, map_location=device)
        if isinstance(state, dict) and "generator_state_dict" in state:
            generator.load_state_dict(state["generator_state_dict"])
        else:
            generator.load_state_dict(state)
        print(f"Loaded generator weights from {weights_path}")

        val_metrics = evaluate(generator, val_loader, device, include_perceptual=False)
        print_metrics("Validation Set", val_metrics)
        test_metrics = evaluate(generator, test_loader, device, include_perceptual=True)
        print_metrics("Test Set", test_metrics)
        return

    # 3. Losses
    content_criterion, adversarial_criterion, perceptual_loss_fn = get_loss_functions(
        device
    )

    # 4. Pretraining (Generator L1)
    pretrained_path = pretrain_cfg.get("save_path") or paths_cfg.get(
        "pretrained_weights"
    )
    if args.resume is None:
        if args.skip_pretrain:
            load_path = paths_cfg.get("pretrained_weights") or pretrained_path
            if load_path and os.path.exists(load_path):
                generator.load_state_dict(torch.load(load_path, map_location=device))
                print(f"Loaded pretrained generator weights from {load_path}")
            else:
                print(
                    f"Pretrained weights not found at {load_path}; starting GAN training from scratch."
                )
        else:
            pretrain_optimizer = build_adam(
                generator.parameters(), {"lr": pretrain_cfg["lr"]}
            )
            pretrain_scheduler = build_plateau_scheduler(
                pretrain_optimizer, pretrain_cfg["scheduler"]
            )
            pretrain(
                generator,
                train_loader,
                val_loader,
                content_criterion,
                pretrain_optimizer,
                pretrain_scheduler,
                device,
                epochs=pretrain_cfg["epochs"],
                save_path=pretrained_path,
            )

    # 5. Adversarial Training
    g_optimizer = build_adam(generator.parameters(), train_cfg["generator_optimizer"])
    d_optimizer = build_adam(
        discriminator.parameters(), train_cfg["discriminator_optimizer"]
    )
    scheduler_g = build_plateau_scheduler(g_optimizer, train_cfg["scheduler"])
    scheduler_d = build_plateau_scheduler(d_optimizer, train_cfg["scheduler"])

    start_epoch = 1
    if args.resume is not None:
        start_epoch = load_checkpoint(
            args.resume,
            generator,
            discriminator,
            g_optimizer,
            d_optimizer,
            scheduler_g,
            scheduler_d,
            device=device,
        )

    num_epochs = args.epochs if args.epochs is not None else train_cfg["num_epochs"]
    checkpoint_interval = train_cfg["checkpoint_interval"]
    checkpoint_dir = paths_cfg["checkpoint_dir"]

    for epoch in range(start_epoch - 1, num_epochs):
        g_loss, d_loss = train_one_epoch(
            generator,
            discriminator,
            train_loader,
            g_optimizer,
            d_optimizer,
            content_criterion,
            perceptual_loss_fn,
            adversarial_criterion,
            lambda_content=loss_cfg["lambda_content"],
            lambda_perceptual=loss_cfg["lambda_perceptual"],
            lambda_adv=loss_cfg["lambda_adv"],
            device=device,
            epoch=epoch,
            num_epochs=num_epochs,
        )

        val_l1, val_percep = validate(
            generator,
            val_loader,
            content_criterion,
            perceptual_loss_fn,
            device=device,
            epoch=epoch,
            num_epochs=num_epochs,
        )

        print(
            f"Epoch [{epoch + 1}/{num_epochs}] "
            f"G_loss: {g_loss:.4f} | D_loss: {d_loss:.4f} | "
            f"Val_L1: {val_l1:.4f} | Val_Percep: {val_percep:.4f}"
        )

        # Keep notebook parity: both schedulers step on val perceptual loss.
        scheduler_g.step(val_percep)
        scheduler_d.step(val_percep)

        if (epoch + 1) % checkpoint_interval == 0:
            save_checkpoint(
                generator,
                discriminator,
                g_optimizer,
                d_optimizer,
                scheduler_g,
                scheduler_d,
                epoch=epoch + 1,
                g_loss=g_loss,
                d_loss=d_loss,
                checkpoint_dir=checkpoint_dir,
            )

    # 6. Save Final Weights & Evaluate
    os.makedirs(saved_weights_dir, exist_ok=True)
    gen_final_path = os.path.join(saved_weights_dir, "generator_final.pth")
    disc_final_path = os.path.join(saved_weights_dir, "discriminator_final.pth")
    torch.save(generator.state_dict(), gen_final_path)
    torch.save(discriminator.state_dict(), disc_final_path)
    print(f"Saved final weights to {saved_weights_dir}")

    val_metrics = evaluate(generator, val_loader, device, include_perceptual=False)
    print_metrics("Validation Set", val_metrics)
    test_metrics = evaluate(generator, test_loader, device, include_perceptual=True)
    print_metrics("Test Set", test_metrics)


if __name__ == "__main__":
    main()
