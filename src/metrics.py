import numpy as np
from skimage.metrics import peak_signal_noise_ratio as compare_psnr
from skimage.metrics import structural_similarity as compare_ssim

def psnr(sr, hr, max_val=1.0):
    """
    sr, hr: torch tensors in [-1,1]
    """
    sr_np = sr.detach().cpu().numpy()
    hr_np = hr.detach().cpu().numpy()

    # Convert to [0, 1] range
    sr_np = (sr_np + 1) / 2.0
    hr_np = (hr_np + 1) / 2.0

    psnr_values = []
    for i in range(sr_np.shape[0]):
        psnr_val = compare_psnr(hr_np[i].transpose(1,2,0), sr_np[i].transpose(1,2,0), data_range=max_val)
        psnr_values.append(psnr_val)
    return np.mean(psnr_values)

def ssim(sr, hr, max_val=1.0): # Default to 1.0
    sr_np = sr.detach().cpu().numpy()
    hr_np = hr.detach().cpu().numpy()

    # Convert to [0, 1] range
    sr_np = (sr_np + 1) / 2.0
    hr_np = (hr_np + 1) / 2.0

    ssim_values = []
    for i in range(sr_np.shape[0]):
        ssim_val = compare_ssim(
            hr_np[i].transpose(1,2,0),
            sr_np[i].transpose(1,2,0),
            channel_axis=2,
            data_range=max_val
        )
        ssim_values.append(ssim_val)
    return np.mean(ssim_values)
