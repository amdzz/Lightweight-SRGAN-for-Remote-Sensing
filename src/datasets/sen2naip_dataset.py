import random
import numpy as np
import rasterio as rio
from skimage.exposure import match_histograms

import torch
from torch.utils.data import Dataset

class SEN2NAIPDataset(Dataset):
    """
    PyTorch Dataset class for the SEN2NAIPv2 tacoreader dataset.
    Handles random cropping, augmentation, and normalization.
    """
    def __init__(self, taco_dataset, phase='train', lr_patch_size=64, scale=4):
        super(SEN2NAIPDataset, self).__init__()

        self.taco_dataset = taco_dataset
        self.phase = phase
        self.lr_patch_size = lr_patch_size
        self.scale = scale
        self.hr_patch_size = lr_patch_size * scale

        print(f"Initialized dataset in '{phase}' phase.")
        print(f"LR patch: {self.lr_patch_size}x{self.lr_patch_size}, HR patch: {self.hr_patch_size}x{self.hr_patch_size}")


    def __len__(self):
        return len(self.taco_dataset)

    def __getitem__(self, idx):
        # Get file paths from tacoreader
        sample = self.taco_dataset.read(idx)
        lr_path = sample.read(0)
        hr_path = sample.read(1)

        try:
            with rio.open(lr_path) as lr_src, rio.open(hr_path) as hr_src:
                # Get full image dimensions (using HR as reference)
                hr_height, hr_width = hr_src.height, hr_src.width

                # Get crop offsets
                if self.phase == 'train':
                    hr_x_offset = random.randint(0, hr_width - self.hr_patch_size)
                    hr_y_offset = random.randint(0, hr_height - self.hr_patch_size)
                else:
                    hr_x_offset = (hr_width - self.hr_patch_size) // 2
                    hr_y_offset = (hr_height - self.hr_patch_size) // 2

                lr_x_offset = hr_x_offset // self.scale
                lr_y_offset = hr_y_offset // self.scale

                lr_window = rio.windows.Window(lr_x_offset, lr_y_offset, self.lr_patch_size, self.lr_patch_size)
                hr_window = rio.windows.Window(hr_x_offset, hr_y_offset, self.hr_patch_size, self.hr_patch_size)

                # Read data (RGB bands only)
                lr_data = lr_src.read([1, 2, 3], window=lr_window) 
                hr_data = hr_src.read([1, 2, 3], window=hr_window)

        except Exception as e:
            print(f"Error reading data at index {idx}: {e}")
            print(f"LR path: {lr_path}, HR path: {hr_path}")
            lr_data = np.zeros((3, self.lr_patch_size, self.lr_patch_size), dtype=np.uint16)
            hr_data = np.zeros((3, self.hr_patch_size, self.hr_patch_size), dtype=np.uint16)


        # Transpose from (C, H, W) to (H, W, C)
        lr_for_hist = np.transpose(lr_data, (1, 2, 0))
        hr_for_hist = np.transpose(hr_data, (1, 2, 0))

        # Perform the matching (HR is matched to LR)
        matched_hr_for_hist = match_histograms(
            image=hr_for_hist,
            reference=lr_for_hist,
            channel_axis=2  
        )

        # Transpose back to (C, H, W)
        hr_data = np.transpose(matched_hr_for_hist, (2, 0, 1))


        # Data Augmentation
        if self.phase == 'train':
            if random.random() < 0.5:
                lr_data = np.ascontiguousarray(lr_data[..., ::-1])
                hr_data = np.ascontiguousarray(hr_data[..., ::-1]) # hr_data is now the matched one

            if random.random() < 0.5:
                lr_data = np.ascontiguousarray(lr_data[:, ::-1, :])
                hr_data = np.ascontiguousarray(hr_data[:, ::-1, :])

            if random.random() < 0.5:
                k = random.randint(1, 3)
                lr_data = np.ascontiguousarray(np.rot90(lr_data, k, axes=(1, 2)))
                hr_data = np.ascontiguousarray(np.rot90(hr_data, k, axes=(1, 2)))

        # Normalization
        lr_data = lr_data.astype(np.float32)
        hr_data = hr_data.astype(np.float32)

        # Scale to [0, 1] 
        lr_data = (lr_data / 5000.0).clip(0, 1)
        hr_data = (hr_data / 5000.0).clip(0, 1)

        # Scale to [-1, 1] 
        lr_data = (lr_data * 2.) - 1.
        hr_data = (hr_data * 2.) - 1.

        lr_tensor = torch.from_numpy(lr_data)
        hr_tensor = torch.from_numpy(hr_data)

        return lr_tensor, hr_tensor
