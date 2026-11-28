import os
import random
import numpy as np
import torch
from torch.utils.data import Subset, DataLoader

def load_sen2naip_dataset(local_dir="."):
    from huggingface_hub import hf_hub_download
    import tacoreader
    
    taco_filename = "sen2naipv2-crosssensor.taco"
    hf_hub_download(
        "tacofoundation/SEN2NAIPv2",
        taco_filename,
        repo_type="dataset",
        local_dir=local_dir,
    )
    dataset = tacoreader.load(os.path.join(local_dir, taco_filename))
    return dataset

def create_splits(raw_dataset, dataset_class, subset_size=4500, random_seed=42,
                   lr_patch_size=64, scale=4, train_frac=0.8, val_frac=0.1):
    """
    Wrap a raw dataset (e.g. from tacoreader.load) into train/val/test Subsets
    using deterministic splitting.

    Args:
        raw_dataset: the underlying dataset object (e.g. tacoreader dataset)
        dataset_class: the Dataset class to instantiate (e.g. SEN2NAIPDataset)
        subset_size: if set and smaller than the full dataset, use a deterministic
                      random subset of this size instead of the full dataset
        random_seed: seed for reproducibility
        lr_patch_size: LR patch size passed to dataset_class
        scale: upscaling factor passed to dataset_class
        train_frac: fraction of samples for training
        val_frac: fraction of samples for validation (remainder -> test)

    Returns:
        train_dataset, val_dataset, test_dataset (torch.utils.data.Subset)
    """
    torch.manual_seed(random_seed)
    np.random.seed(random_seed)
    random.seed(random_seed)

    print("Creating train and validation dataset instances...")
    train_full = dataset_class(raw_dataset, phase='train', lr_patch_size=lr_patch_size, scale=scale)
    val_full = dataset_class(raw_dataset, phase='val', lr_patch_size=lr_patch_size, scale=scale)

    n_total = len(train_full)

    if subset_size is not None and subset_size < n_total:
        print(f"Using a deterministic subset of {subset_size} samples (seed={random_seed}).")
        gen = torch.Generator().manual_seed(random_seed)
        indices = torch.randperm(n_total, generator=gen)[:subset_size].tolist()
    else:
        print("Using full dataset.")
        indices = list(range(n_total))

    train_size = int(train_frac * len(indices))
    val_size = int(val_frac * len(indices))
    test_size = len(indices) - train_size - val_size

    print(f"Split sizes: train={train_size}, val={val_size}, test={test_size}")

    train_indices = indices[:train_size]
    val_indices = indices[train_size:train_size + val_size]
    test_indices = indices[train_size + val_size:]

    train_dataset = Subset(train_full, train_indices)
    val_dataset = Subset(val_full, val_indices)
    test_dataset = Subset(val_full, test_indices)

    print(f"Final split: {len(train_dataset)} train, {len(val_dataset)} val, {len(test_dataset)} test samples.")

    return train_dataset, val_dataset, test_dataset


def create_dataloaders(train_dataset, val_dataset, test_dataset,
                        batch_size=8, num_workers=2, pin_memory=True):
    """
    Wrap train/val/test datasets into DataLoaders.

    Returns:
        train_loader, val_loader, test_loader
    """
    train_loader = DataLoader(
        dataset=train_dataset, batch_size=batch_size,
        shuffle=True, num_workers=num_workers, pin_memory=pin_memory
    )

    val_loader = DataLoader(
        dataset=val_dataset, batch_size=batch_size,
        shuffle=False, num_workers=num_workers, pin_memory=pin_memory
    )

    test_loader = DataLoader(
        dataset=test_dataset, batch_size=batch_size,
        shuffle=False, num_workers=num_workers, pin_memory=pin_memory
    )

    print("Created Train, Validation, and Test DataLoaders.")

    return train_loader, val_loader, test_loader
