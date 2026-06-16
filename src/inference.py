import numpy as np
import matplotlib.pyplot as plt
import rasterio as rio
import torch


def inference_sliding_window(generator, lr_image, patch_size=64, stride=48, scale=4):
    """
    Runs inference on an arbitrarily large LR image using an overlapping
    sliding window, then blends overlapping regions by averaging.

    Args:
        generator: the Generator model (already on the correct device).
        lr_image: (C, H, W) torch tensor with values in [-1, 1].
        patch_size: size of the LR patch fed to the generator.
        stride: sliding step; smaller than patch_size gives overlap/blending.
        scale: super-resolution scale factor.

    Returns:
        sr_image: (C, H*scale, W*scale) torch tensor with values in [-1, 1].
    """
    device = next(generator.parameters()).device
    c, h, w = lr_image.shape
    hr_h, hr_w = h * scale, w * scale

    sr_image = torch.zeros((c, hr_h, hr_w), device=device)
    weight_map = torch.zeros((c, hr_h, hr_w), device=device)

    generator.eval()
    with torch.no_grad():
        for y in range(0, h - patch_size + 1, stride):
            for x in range(0, w - patch_size + 1, stride):
                lr_patch = lr_image[:, y:y + patch_size, x:x + patch_size]
                lr_patch = lr_patch.unsqueeze(0).to(device)

                sr_patch = generator(lr_patch).squeeze(0)

                y_hr = y * scale
                x_hr = x * scale
                hr_patch_size = patch_size * scale

                sr_image[:, y_hr:y_hr + hr_patch_size, x_hr:x_hr + hr_patch_size] += sr_patch
                weight_map[:, y_hr:y_hr + hr_patch_size, x_hr:x_hr + hr_patch_size] += 1

    # Average overlapping regions; clamp to avoid division by zero at edges
    sr_image = sr_image / weight_map.clamp(min=1)
    return sr_image


def inference_direct(generator, lr_image):
    """
    Runs a single forward pass on the full LR image.

    Faster than sliding window, but may run out of memory on large images.
    Safe to use when both spatial dimensions are <= 256 px.

    Args:
        generator: the Generator model.
        lr_image: (C, H, W) torch tensor with values in [-1, 1].

    Returns:
        sr_image: (C, H*scale, W*scale) torch tensor with values in [-1, 1].
    """
    device = next(generator.parameters()).device

    generator.eval()
    with torch.no_grad():
        lr_batch = lr_image.unsqueeze(0).to(device)
        sr_batch = generator(lr_batch)
        sr_image = sr_batch.squeeze(0)

    return sr_image


def inference_full_image(generator, lr_image_path, output_path,
                          patch_size=64, stride=48, scale=4):
    """
    Loads a full Sentinel-2 GeoTIFF, runs sliding-window SR, and saves the
    result as a GeoTIFF at the target resolution.

    Args:
        generator: the Generator model.
        lr_image_path: path to the input LR GeoTIFF.
        output_path: path to save the SR GeoTIFF.
        patch_size, stride, scale: passed to inference_sliding_window.

    Returns:
        sr_tensor: (C, H*scale, W*scale) float tensor in [-1, 1].
    """
    with rio.open(lr_image_path) as src:
        lr_data = src.read([1, 2, 3]).astype(np.float32)
        profile = src.profile.copy()

    # Normalize: [0, 5000] -> [-1, 1]
    lr_data = (lr_data / 5000.0).clip(0, 1)
    lr_data = (lr_data * 2.0) - 1.0
    lr_tensor = torch.from_numpy(lr_data)

    sr_tensor = inference_sliding_window(
        generator, lr_tensor,
        patch_size=patch_size,
        stride=stride,
        scale=scale,
    )

    # Denormalize: [-1, 1] -> [0, 5000], clamp to uint16
    sr_data = ((sr_tensor.cpu().numpy() + 1.0) / 2.0 * 5000.0).clip(0, 65535).astype(np.uint16)

    profile.update({
        "height": sr_data.shape[1],
        "width": sr_data.shape[2],
        "transform": profile["transform"] * profile["transform"].scale(
            1 / scale, 1 / scale
        ),
    })

    with rio.open(output_path, "w", **profile) as dst:
        dst.write(sr_data)

    print(f"Saved SR GeoTIFF to {output_path}")
    return sr_tensor


def inference_from_taco(generator, taco_dataset, sample_idx,
                         patch_size=64, stride=48, scale=4,
                         visualize=True, save_path=None):
    """
    Reads an LR/HR pair from a .taco dataset, auto-selects the inference
    method (direct for small images, sliding window for large ones),
    and optionally visualizes and saves the result.

    Args:
        generator: the Generator model.
        taco_dataset: raw taco dataset object (from tacoreader.load(...)).
        sample_idx: integer index of the sample to process.
        patch_size, stride, scale: passed to inference_sliding_window.
        visualize: if True, shows LR / SR / HR side-by-side with matplotlib.
        save_path: if provided, saves the SR output as a GeoTIFF here.
            Requires HR ground truth to exist (for profile reference).

    Returns:
        (sr_tensor, lr_data, hr_data):
            sr_tensor -- (C, H*scale, W*scale) float tensor in [-1, 1].
            lr_data   -- (C, H, W) numpy array in [-1, 1].
            hr_data   -- (C, H', W') numpy array in raw DN values,
                         or None if HR was unavailable.
    """
    # --- Load raw data from taco ---
    sample = taco_dataset.read(sample_idx)
    lr_path = sample.read(0)
    hr_path = sample.read(1)

    print(f"Processing sample {sample_idx}")
    print(f"LR path: {lr_path}")
    print(f"HR path: {hr_path}")

    with rio.open(lr_path) as src:
        lr_data = src.read([1, 2, 3])
        lr_profile = src.profile.copy()
        print(f"LR image size: {lr_data.shape}")

    hr_data = None
    if hr_path:
        try:
            print("Attempting to open HR file...")
            with rio.open(hr_path) as src:
                hr_data = src.read([1, 2, 3])
                print(f"HR image loaded — size: {hr_data.shape}")
        except Exception as e:
            print(f"Could not read HR file: {e}")
            hr_data = None
    else:
        print("HR path is None or empty — skipping HR load.")

    # --- Normalize LR ---
    lr_data = lr_data.astype(np.float32)
    lr_data = (lr_data / 5000.0).clip(0, 1)
    lr_data = (lr_data * 2.0) - 1.0
    lr_tensor = torch.from_numpy(lr_data)

    # --- Choose inference method based on image size ---
    h, w = lr_data.shape[1], lr_data.shape[2]
    if h <= 256 and w <= 256:
        print("Using direct inference (small image)")
        sr_tensor = inference_direct(generator, lr_tensor)
    else:
        print(f"Using sliding window inference (large image: {h}x{w})")
        sr_tensor = inference_sliding_window(
            generator, lr_tensor,
            patch_size=patch_size,
            stride=stride,
            scale=scale,
        )

    # Denormalize SR for display / saving: [-1, 1] -> [0, 1]
    sr_data = ((sr_tensor.cpu().numpy() + 1.0) / 2.0).clip(0, 1)

    # --- Visualize ---
    if visualize:
        lr_rgb = ((lr_data + 1) / 2).transpose(1, 2, 0).clip(0, 1)
        sr_rgb = sr_data.transpose(1, 2, 0)

        if hr_data is not None:
            fig, axes = plt.subplots(1, 3, figsize=(18, 6))
            axes[0].imshow(lr_rgb)
            axes[0].set_title(f"LR Input ({h}x{w})")
            axes[0].axis("off")

            axes[1].imshow(sr_rgb)
            axes[1].set_title(f"SR Output ({h * scale}x{w * scale})")
            axes[1].axis("off")

            hr_rgb = (hr_data / 5000.0).clip(0, 1).transpose(1, 2, 0)
            axes[2].imshow(hr_rgb)
            axes[2].set_title("HR Ground Truth")
            axes[2].axis("off")
        else:
            fig, axes = plt.subplots(1, 2, figsize=(12, 6))
            axes[0].imshow(lr_rgb)
            axes[0].set_title(f"LR Input ({h}x{w})")
            axes[0].axis("off")

            axes[1].imshow(sr_rgb)
            axes[1].set_title(f"SR Output ({h * scale}x{w * scale})")
            axes[1].axis("off")

        plt.tight_layout()
        plt.show()

    if save_path is not None:
        sr_save = (sr_data * 5000.0).clip(0, 65535).astype(np.uint16)

        sr_profile = lr_profile.copy()
        sr_profile.update({
            "height": sr_save.shape[1],
            "width": sr_save.shape[2],
            "transform": lr_profile["transform"] * lr_profile["transform"].scale(
                1 / scale, 1 / scale
            ),
        })

        with rio.open(save_path, "w", **sr_profile) as dst:
            dst.write(sr_save)
        print(f"Saved SR output to {save_path}")

    return sr_tensor, lr_data, hr_data
