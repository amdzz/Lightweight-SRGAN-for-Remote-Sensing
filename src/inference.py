"""
    inference_sliding_window      — arbitrarily large images via overlapping
                                    patches with proper edge padding.
    inference_direct              — single forward pass (small images only).
    inference_full_image          — load GeoTIFF → SR → save GeoTIFF.
    inference_full_image_with_viz — same as above but shows LR vs SR plot;
                                    no HR required.
    inference_from_taco           — reads LR/HR pair from a .taco dataset,
                                    auto-selects inference method, visualizes.
    evaluate_and_save_figure      — bounding box comparison (LR / Bicubic / SR
                                    / HR) with PSNR, SSIM, and PI metrics.
    evaluate_blind_sentinel_full  — blind inference on raw Sentinel-2 (no HR);
                                    reports no-reference PI and NIQE metrics.
    measure_inference_time        — GPU latency (ms) and FPS via CUDA events.
"""

import os

import cv2
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import rasterio as rio
import torch
import torch.nn.functional as F
from matplotlib.gridspec import GridSpec
from rasterio.windows import Window
from skimage.exposure import match_histograms

from .metrics import psnr, ssim

def inference_sliding_window(generator, lr_image, patch_size=64, stride=48, scale=4):
    """
    Runs inference on an arbitrarily large LR image using an overlapping
    sliding window.  Edge patches are padded with 'reflect' mode so the
    entire image is covered (no missing border strips).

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
        for y in range(0, h, stride):
            for x in range(0, w, stride):
                # Clamp to image bounds
                y_end = min(y + patch_size, h)
                x_end = min(x + patch_size, w)

                # Adjust start so the patch is always patch_size × patch_size
                y_start = max(0, y_end - patch_size)
                x_start = max(0, x_end - patch_size)

                lr_patch = lr_image[:, y_start:y_end, x_start:x_end]

                # Pad if still undersized (image smaller than patch_size)
                if lr_patch.shape[1] < patch_size or lr_patch.shape[2] < patch_size:
                    pad_h = patch_size - lr_patch.shape[1]
                    pad_w = patch_size - lr_patch.shape[2]
                    lr_patch = F.pad(lr_patch, (0, pad_w, 0, pad_h), mode="reflect")

                sr_patch = generator(lr_patch.unsqueeze(0).to(device)).squeeze(0)

                # Crop SR patch back to the actual (unpadded) output size
                sr_h = (y_end - y_start) * scale
                sr_w = (x_end - x_start) * scale
                sr_patch = sr_patch[:, :sr_h, :sr_w]

                y_hr = y_start * scale
                x_hr = x_start * scale
                sr_image[:, y_hr:y_hr + sr_h, x_hr:x_hr + sr_w] += sr_patch
                weight_map[:, y_hr:y_hr + sr_h, x_hr:x_hr + sr_w] += 1

    sr_image = sr_image / weight_map.clamp(min=1)
    return sr_image


def inference_direct(generator, lr_image):
    """
    Runs a single forward pass on the full LR image.

    Faster than sliding window but may OOM on large images.
    Safe when both spatial dimensions are <= 256 px.

    Args:
        generator: the Generator model.
        lr_image: (C, H, W) torch tensor with values in [-1, 1].

    Returns:
        sr_image: (C, H*scale, W*scale) torch tensor with values in [-1, 1].
    """
    device = next(generator.parameters()).device

    generator.eval()
    with torch.no_grad():
        sr_image = generator(lr_image.unsqueeze(0).to(device)).squeeze(0)

    return sr_image


# ---------------------------------------------------------------------------
# File-level helpers
# ---------------------------------------------------------------------------

def inference_full_image(generator, lr_image_path, output_path,
                          patch_size=64, stride=48, scale=4):
    """
    Loads a full Sentinel-2 GeoTIFF, runs sliding-window SR, and saves the
    result as a 3-band uint16 GeoTIFF at the target resolution.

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
        patch_size=patch_size, stride=stride, scale=scale,
    )

    # Denormalize: [-1, 1] -> [0, 5000] uint16
    sr_data = ((sr_tensor.cpu().numpy() + 1.0) / 2.0 * 5000.0).clip(0, 65535).astype(np.uint16)

    profile.update({
        "count": 3,
        "height": sr_data.shape[1],
        "width": sr_data.shape[2],
        "dtype": "uint16",
        "transform": profile["transform"] * profile["transform"].scale(
            1 / scale, 1 / scale
        ),
    })

    with rio.open(output_path, "w", **profile) as dst:
        dst.write(sr_data)

    print(f"Saved SR GeoTIFF to {output_path}")
    return sr_tensor


def inference_full_image_with_viz(generator, lr_image_path, output_path=None,
                                   patch_size=64, stride=48, scale=4):
    """
    Loads a full Sentinel-2 GeoTIFF, runs SR, visualizes LR vs SR side-by-side,
    and optionally saves the SR output.  No HR ground truth required.

    Args:
        generator: the Generator model.
        lr_image_path: path to the input LR GeoTIFF.
        output_path: if provided, saves the SR result here as a GeoTIFF.
        patch_size, stride, scale: passed to inference_sliding_window.

    Returns:
        sr_tensor: (C, H*scale, W*scale) float tensor in [-1, 1].
    """
    with rio.open(lr_image_path) as src:
        lr_data = src.read([1, 2, 3])
        profile = src.profile.copy()

    print(f"LR image size: {lr_data.shape}")

    lr_data = lr_data.astype(np.float32)
    lr_data = (lr_data / 5000.0).clip(0, 1)
    lr_data = (lr_data * 2.0) - 1.0
    lr_tensor = torch.from_numpy(lr_data)

    print("Running super-resolution inference...")
    sr_tensor = inference_sliding_window(
        generator, lr_tensor,
        patch_size=patch_size, stride=stride, scale=scale,
    )

    # Denormalize for display
    sr_display = ((sr_tensor.cpu().numpy() + 1.0) / 2.0).clip(0, 1)
    lr_display = ((lr_data + 1.0) / 2.0).clip(0, 1)

    fig, axes = plt.subplots(1, 2, figsize=(14, 7))
    axes[0].imshow(lr_display.transpose(1, 2, 0))
    axes[0].set_title(f"LR Input ({lr_data.shape[1]}x{lr_data.shape[2]})")
    axes[0].axis("off")

    axes[1].imshow(sr_display.transpose(1, 2, 0))
    axes[1].set_title(f"SR Output ({sr_display.shape[1]}x{sr_display.shape[2]})")
    axes[1].axis("off")

    plt.tight_layout()
    plt.show()

    if output_path:
        sr_save = (sr_display * 5000.0).clip(0, 65535).astype(np.uint16)
        profile.update({
            "count": 3,
            "height": sr_save.shape[1],
            "width": sr_save.shape[2],
            "dtype": "uint16",
            "transform": profile["transform"] * profile["transform"].scale(
                1 / scale, 1 / scale
            ),
        })
        with rio.open(output_path, "w", **profile) as dst:
            dst.write(sr_save)
        print(f"Saved SR image to {output_path}")

    return sr_tensor


def inference_from_taco(generator, taco_dataset, sample_idx,
                         patch_size=64, stride=48, scale=4,
                         visualize=True, save_path=None):
    """
    Reads an LR/HR pair from a .taco dataset, auto-selects the inference
    method (direct <= 256 px, sliding window otherwise), and optionally
    visualizes and saves the result.

    Args:
        generator: the Generator model.
        taco_dataset: raw taco dataset object (from tacoreader.load(...)).
        sample_idx: integer index of the sample to process.
        patch_size, stride, scale: passed to inference_sliding_window.
        visualize: if True, shows LR / SR (/ HR) side-by-side.
        save_path: if provided, saves the SR output as a GeoTIFF.

    Returns:
        (sr_tensor, lr_data, hr_data):
            sr_tensor -- (C, H*scale, W*scale) float tensor in [-1, 1].
            lr_data   -- (C, H, W) numpy array in [-1, 1].
            hr_data   -- (C, H', W') numpy array in raw DN values, or None.
    """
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
    else:
        print("HR path is None or empty — skipping HR load.")

    # Normalize LR: raw DN -> [-1, 1]
    lr_data = lr_data.astype(np.float32)
    lr_data = (lr_data / 5000.0).clip(0, 1)
    lr_data = (lr_data * 2.0) - 1.0
    lr_tensor = torch.from_numpy(lr_data)

    h, w = lr_data.shape[1], lr_data.shape[2]
    if h <= 256 and w <= 256:
        print("Using direct inference (small image)")
        sr_tensor = inference_direct(generator, lr_tensor)
    else:
        print(f"Using sliding window inference (large image: {h}x{w})")
        sr_tensor = inference_sliding_window(
            generator, lr_tensor,
            patch_size=patch_size, stride=stride, scale=scale,
        )

    sr_data = ((sr_tensor.cpu().numpy() + 1.0) / 2.0).clip(0, 1)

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
            axes[2].imshow((hr_data / 5000.0).clip(0, 1).transpose(1, 2, 0))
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
            "count": 3,
            "height": sr_save.shape[1],
            "width": sr_save.shape[2],
            "dtype": "uint16",
            "transform": lr_profile["transform"] * lr_profile["transform"].scale(
                1 / scale, 1 / scale
            ),
        })
        with rio.open(save_path, "w", **sr_profile) as dst:
            dst.write(sr_save)
        print(f"Saved SR output to {save_path}")

    return sr_tensor, lr_data, hr_data


# ---------------------------------------------------------------------------
# Evaluation / figure export
# ---------------------------------------------------------------------------

def evaluate_and_save_figure(model, model_name, lr_path, hr_path,
                              output_dir="manuscript_figures",
                              read_center=None, read_size=256,
                              zoom_coords=(100, 100), zoom_size=(64, 64),
                              scale=4, device="cuda"):
    """
    Bounding-box comparison figure with HR ground truth.

    Reads a patch from paired LR/HR GeoTIFFs, runs SR and bicubic upsampling,
    computes PSNR / SSIM / PI for both, and exports individual patch PNGs plus
    a combined manuscript figure.

    Requires:
        pip install pyiqa

    Args:
        model: the Generator model.
        model_name: string label used in plot titles and saved filenames.
        lr_path, hr_path: paths to paired LR and HR GeoTIFFs.
        output_dir: root directory for saved figures.
        read_center: (x, y) top-left pixel of the HR crop in HR coords.
            Defaults to image centre if None.
        read_size: spatial size (px) of the HR crop (square).
        zoom_coords: (x, y) top-left of the zoom patch within the crop.
        zoom_size: (w, h) size of the zoom patch.
        scale: SR scale factor.
        device: torch device string.

    Returns:
        dict with keys psnr_bi, ssim_bi, pi_bi, psnr_sr, ssim_sr, pi_sr, pi_hr.
    """
    import pyiqa

    sample_name = os.path.splitext(os.path.basename(lr_path))[0].replace("_lr", "")
    save_path = os.path.join(output_dir, sample_name)
    os.makedirs(save_path, exist_ok=True)

    pi_metric = pyiqa.create_metric("pi", device=device)
    lr_read_size = read_size // scale

    with rio.open(lr_path) as lr_src, rio.open(hr_path) as hr_src:
        hr_h, hr_w = hr_src.height, hr_src.width

        if read_center is None:
            hr_x, hr_y = (hr_w - read_size) // 2, (hr_h - read_size) // 2
        else:
            hr_x, hr_y = read_center
            hr_x = max(0, min(hr_x, hr_w - read_size))
            hr_y = max(0, min(hr_y, hr_h - read_size))

        lr_x, lr_y = hr_x // scale, hr_y // scale
        lr_data = lr_src.read([1, 2, 3], window=Window(lr_x, lr_y, lr_read_size, lr_read_size))
        hr_data = hr_src.read([1, 2, 3], window=Window(hr_x, hr_y, read_size, read_size))

    # Histogram matching: align HR colour to LR
    lr_vis = lr_data.transpose(1, 2, 0)
    hr_matched = match_histograms(hr_data.transpose(1, 2, 0), lr_vis, channel_axis=2)
    hr_data_matched = hr_matched.transpose(2, 0, 1)

    # Normalize to [-1, 1]
    lr_norm = (lr_data.astype(np.float32) / 5000.0).clip(0, 1) * 2.0 - 1.0
    hr_norm = (hr_data_matched.astype(np.float32) / 5000.0).clip(0, 1) * 2.0 - 1.0

    lr_tensor = torch.from_numpy(lr_norm).float().unsqueeze(0).to(device)
    hr_tensor = torch.from_numpy(hr_norm).float().unsqueeze(0).to(device)

    with torch.no_grad():
        sr_tensor = model(lr_tensor)

    bicubic_tensor = F.interpolate(lr_tensor, size=(read_size, read_size),
                                    mode="bicubic", align_corners=False)

    # Metrics
    psnr_bi = psnr(bicubic_tensor, hr_tensor)
    ssim_bi = ssim(bicubic_tensor, hr_tensor)
    psnr_sr = psnr(sr_tensor, hr_tensor)
    ssim_sr = ssim(sr_tensor, hr_tensor)

    sr_01 = ((sr_tensor + 1.0) / 2.0).clamp(0, 1)
    bi_01 = ((bicubic_tensor + 1.0) / 2.0).clamp(0, 1)
    hr_01 = ((hr_tensor + 1.0) / 2.0).clamp(0, 1)

    pi_bi = pi_metric(bi_01).item()
    pi_sr = pi_metric(sr_01).item()
    pi_hr = pi_metric(hr_01).item()

    def to_visual(tensor):
        img = tensor.squeeze().cpu().detach().numpy()
        return np.transpose(((img + 1.0) / 2.0).clip(0, 1), (1, 2, 0))

    full_hr = to_visual(hr_tensor)
    full_bi = to_visual(bicubic_tensor)
    full_sr = to_visual(sr_tensor)
    full_lr_vis = cv2.resize(
        (lr_data.astype(np.float32) / 5000.0).clip(0, 1).transpose(1, 2, 0),
        (read_size, read_size), interpolation=cv2.INTER_NEAREST,
    )

    # Zoom patches
    zx, zy = zoom_coords
    zw, zh = zoom_size
    zx = max(0, min(zx, read_size - zw))
    zy = max(0, min(zy, read_size - zh))

    patch_hr = full_hr[zy:zy + zh, zx:zx + zw]
    patch_lr = full_lr_vis[zy:zy + zh, zx:zx + zw]
    patch_bi = full_bi[zy:zy + zh, zx:zx + zw]
    patch_sr = full_sr[zy:zy + zh, zx:zx + zw]

    def save_rgb_img(filename, img_float):
        img_uint8 = (img_float * 255).round().astype(np.uint8)
        cv2.imwrite(
            os.path.join(save_path, filename),
            cv2.cvtColor(img_uint8, cv2.COLOR_RGB2BGR),
        )

    # Context image with red bounding box
    hr_boxed = cv2.cvtColor((full_hr * 255).round().astype(np.uint8), cv2.COLOR_RGB2BGR).copy()
    cv2.rectangle(hr_boxed, (zx, zy), (zx + zw, zy + zh), (0, 0, 255), 2)
    cv2.imwrite(os.path.join(save_path, "0_Context_HR_Boxed.png"), hr_boxed)

    save_rgb_img("1_Patch_HR.png", patch_hr)
    save_rgb_img("2_Patch_LR.png", patch_lr)
    save_rgb_img("3_Patch_Bicubic.png", patch_bi)
    save_rgb_img(f"4_Patch_{model_name.replace(' ', '_')}.png", patch_sr)

    # Manuscript figure
    fig = plt.figure(figsize=(12, 6), dpi=300)
    gs = GridSpec(2, 4, figure=fig, wspace=0.3, hspace=0.3)

    ax_main = fig.add_subplot(gs[:, 0:2])
    ax_main.imshow(full_hr)
    ax_main.axis("off")
    ax_main.add_patch(patches.Rectangle(
        (zx, zy), zw, zh, linewidth=2.5, edgecolor="red", facecolor="none"
    ))

    def plot_patch(ax, img, title):
        ax.imshow(img)
        ax.set_title(title, fontsize=10, y=-0.35)
        ax.axis("off")

    plot_patch(fig.add_subplot(gs[0, 2]), patch_hr, f"HR\nPI: {pi_hr:.4f}")
    plot_patch(fig.add_subplot(gs[0, 3]), patch_lr, "LR")
    plot_patch(fig.add_subplot(gs[1, 2]), patch_bi,
               f"Bicubic\nPSNR: {psnr_bi:.2f} / SSIM: {ssim_bi:.4f}\nPI: {pi_bi:.4f}")
    plot_patch(fig.add_subplot(gs[1, 3]), patch_sr,
               f"{model_name}\nPSNR: {psnr_sr:.2f} / SSIM: {ssim_sr:.4f}\nPI: {pi_sr:.4f}")

    plt.show()
    print(f"Figures saved to: {save_path}")

    return {
        "psnr_bi": psnr_bi, "ssim_bi": ssim_bi, "pi_bi": pi_bi,
        "psnr_sr": psnr_sr, "ssim_sr": ssim_sr, "pi_sr": pi_sr,
        "pi_hr": pi_hr,
    }


def evaluate_blind_sentinel_full(model, model_name, img_path,
                                  output_dir="thesis_exports_blind",
                                  zoom_coords=(100, 100), zoom_size=(64, 64),
                                  scale=4, device="cuda"):
    """
    Blind inference on a raw Sentinel-2 image (no HR ground truth).

    Runs SR and bicubic upsampling, computes no-reference PI and NIQE metrics
    for both, and exports patch PNGs plus a combined figure.

    Requires:
        pip install pyiqa

    Args:
        model: the Generator model.
        model_name: string label used in plot titles and saved filenames.
        img_path: path to a raw Sentinel-2 GeoTIFF (LR input).
        output_dir: root directory for saved figures.
        zoom_coords: (x, y) top-left of the zoom patch in SR/output coords.
        zoom_size: (w, h) size of the zoom patch.
        scale: SR scale factor.
        device: torch device string.

    Returns:
        dict with keys pi_bi, niqe_bi, pi_sr, niqe_sr.
    """
    import pyiqa

    sample_name = os.path.splitext(os.path.basename(img_path))[0]
    save_path = os.path.join(output_dir, sample_name)
    os.makedirs(save_path, exist_ok=True)

    pi_metric = pyiqa.create_metric("pi", device=device)
    niqe_metric = pyiqa.create_metric("niqe", device=device)

    with rio.open(img_path) as src:
        lr_data = src.read([1, 2, 3])
        lr_h, lr_w = src.height, src.width

    hr_h, hr_w = lr_h * scale, lr_w * scale

    lr_data_norm = (lr_data.astype(np.float32) / 5000.0).clip(0, 1)
    lr_norm = (lr_data_norm * 2.0) - 1.0
    lr_tensor = torch.from_numpy(lr_norm).float().unsqueeze(0).to(device)

    with torch.no_grad():
        sr_tensor = model(lr_tensor)

    bicubic_tensor = F.interpolate(lr_tensor, scale_factor=scale,
                                    mode="bicubic", align_corners=False)

    sr_01 = ((sr_tensor + 1.0) / 2.0).clamp(0, 1)
    bi_01 = ((bicubic_tensor + 1.0) / 2.0).clamp(0, 1)

    pi_bi = pi_metric(bi_01).item()
    niqe_bi = niqe_metric(bi_01).item()
    pi_sr = pi_metric(sr_01).item()
    niqe_sr = niqe_metric(sr_01).item()

    def to_visual(tensor):
        img = tensor.squeeze().cpu().detach().numpy()
        return np.transpose(((img + 1.0) / 2.0).clip(0, 1), (1, 2, 0))

    full_bi = to_visual(bicubic_tensor)
    full_sr = to_visual(sr_tensor)
    full_lr_vis = cv2.resize(
        lr_data_norm.transpose(1, 2, 0),
        (hr_w, hr_h), interpolation=cv2.INTER_NEAREST,
    )

    zx, zy = zoom_coords
    zw, zh = zoom_size
    zx = max(0, min(zx, hr_w - zw))
    zy = max(0, min(zy, hr_h - zh))

    patch_lr = full_lr_vis[zy:zy + zh, zx:zx + zw]
    patch_bi = full_bi[zy:zy + zh, zx:zx + zw]
    patch_sr = full_sr[zy:zy + zh, zx:zx + zw]

    def save_rgb_img(filename, img_float):
        img_uint8 = (img_float * 255).round().astype(np.uint8)
        cv2.imwrite(
            os.path.join(save_path, filename),
            cv2.cvtColor(img_uint8, cv2.COLOR_RGB2BGR),
        )

    # Context image with bounding box
    lr_boxed = cv2.cvtColor(
        (full_lr_vis * 255).round().astype(np.uint8), cv2.COLOR_RGB2BGR
    ).copy()
    cv2.rectangle(lr_boxed, (zx, zy), (zx + zw, zy + zh), (0, 0, 255), 2)
    cv2.imwrite(os.path.join(save_path, "0_Context_Original_Boxed.png"), lr_boxed)

    save_rgb_img("1_Patch_Original_Input.png", patch_lr)
    save_rgb_img("2_Patch_Bicubic.png", patch_bi)
    save_rgb_img(f"3_Patch_{model_name.replace(' ', '_')}.png", patch_sr)

    fig = plt.figure(figsize=(12, 6.5), dpi=300)
    gs = GridSpec(2, 4, figure=fig, wspace=0.3, hspace=0.4)

    ax_main = fig.add_subplot(gs[:, 0:2])
    ax_main.imshow(full_lr_vis)
    ax_main.axis("off")
    ax_main.set_title(
        f"Context (Original Sentinel-2 Input)\nOutput Size: {hr_w}x{hr_h}",
        fontsize=11, y=-0.1,
    )
    ax_main.add_patch(patches.Rectangle(
        (zx, zy), zw, zh, linewidth=2.5, edgecolor="red", facecolor="none"
    ))

    def plot_patch(ax, img, title):
        ax.imshow(img)
        ax.set_title(title, fontsize=10, y=-0.35)
        ax.axis("off")

    plot_patch(fig.add_subplot(gs[0, 2:4]), patch_lr, "Original Input Patch")
    plot_patch(fig.add_subplot(gs[1, 2]), patch_bi,
               f"Bicubic\nPI: {pi_bi:.2f} | NIQE: {niqe_bi:.2f}")
    plot_patch(fig.add_subplot(gs[1, 3]), patch_sr,
               f"{model_name}\nPI: {pi_sr:.2f} | NIQE: {niqe_sr:.2f}")

    plt.show()
    print(f"SR images saved to: {save_path}")

    return {"pi_bi": pi_bi, "niqe_bi": niqe_bi, "pi_sr": pi_sr, "niqe_sr": niqe_sr}


# ---------------------------------------------------------------------------
# Benchmarking
# ---------------------------------------------------------------------------

def measure_inference_time(model, input_size=(1, 3, 64, 64),
                            num_warmups=50, num_runs=100):
    """
    Measures GPU inference latency using CUDA events (more accurate than
    wall-clock timing due to GPU async execution).

    Args:
        model: the model to benchmark (moved to CUDA internally).
        input_size: shape of the dummy input tensor (B, C, H, W).
        num_warmups: number of warm-up passes before timing starts.
        num_runs: number of timed passes.

    Returns:
        (mean_ms, std_ms, fps):
            mean_ms -- mean latency per inference in milliseconds.
            std_ms  -- standard deviation across runs.
            fps     -- frames per second (1000 / mean_ms).
    """
    device = torch.device("cuda")
    model = model.to(device)
    model.eval()

    dummy_input = torch.randn(*input_size).to(device)

    with torch.no_grad():
        for _ in range(num_warmups):
            _ = model(dummy_input)
    torch.cuda.synchronize()

    starter = torch.cuda.Event(enable_timing=True)
    ender = torch.cuda.Event(enable_timing=True)
    timings = np.zeros((num_runs, 1))

    with torch.no_grad():
        for i in range(num_runs):
            starter.record()
            _ = model(dummy_input)
            ender.record()
            torch.cuda.synchronize()
            timings[i] = starter.elapsed_time(ender)

    mean_ms = float(np.mean(timings))
    std_ms = float(np.std(timings))
    fps = 1000.0 / mean_ms

    return mean_ms, std_ms, fps
