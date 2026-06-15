import matplotlib.pyplot as plt
import numpy as np

def show_lr_sr_hr(lr, sr, hr, idx=0):
    """
    lr, sr, hr: torch tensors in [-1,1], shape (B, C, H, W)
    idx: batch index
    """
    # Pilih sample
    lr_img = lr[idx].detach().cpu().numpy().transpose(1,2,0)
    sr_img = sr[idx].detach().cpu().numpy().transpose(1,2,0)
    hr_img = hr[idx].detach().cpu().numpy().transpose(1,2,0)

    # Convert [-1,1] -> [0,1] untuk imshow
    lr_img = (lr_img + 1)/2
    sr_img = (sr_img + 1)/2
    hr_img = (hr_img + 1)/2

    # Plot
    fig, ax = plt.subplots(1,3, figsize=(15,5))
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

def sanity_check(dataloader, phase="Train Aug"):
    """
    Pulls a single batch from a DataLoader, prints shape/range statistics,
    and visualizes the first LR and HR image pair.
    
    Args:
        dataloader: PyTorch DataLoader instance object.
        phase (str): Descriptive string for the plot titles (e.g., 'Train Aug', 'Val').
    """
    print(f"Pulling one batch from dataloader...")
    lr, hr = next(iter(dataloader))

    # Print diagnostics
    print(f"LR batch shape: {lr.shape}")  
    print(f"HR batch shape: {hr.shape}")  
    print(f"LR data range: {lr.min():.2f} to {lr.max():.2f}") 
    print(f"HR data range: {hr.min():.2f} to {hr.max():.2f}") 

    # Extract the first sample, move to CPU, and convert to numpy
    lr_img = lr[0].detach().cpu().numpy()
    hr_img = hr[0].detach().cpu().numpy()

    # Denormalize from [-1, 1] to [0, 1]
    lr_img = (lr_img + 1.0) / 2.0
    hr_img = (hr_img + 1.0) / 2.0

    # Transpose from (C, H, W) to (H, W, C) for matplotlib
    lr_img = np.transpose(lr_img, (1, 2, 0))
    hr_img = np.transpose(hr_img, (1, 2, 0))

    # Plotting
    fig, ax = plt.subplots(1, 2, figsize=(10, 5))
    
    ax[0].imshow(lr_img)
    ax[0].set_title(f"LR Patch ({phase})")
    ax[0].axis("off")
    
    ax[1].imshow(hr_img)
    ax[1].set_title(f"HR Patch ({phase})")
    ax[1].axis("off")
    
    plt.tight_layout()
    plt.show()
