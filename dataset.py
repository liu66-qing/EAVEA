"""BTCV 3D dataset for TAVEA experiments."""
import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader


class BTCVDataset(Dataset):
    """BTCV dataset from preprocessed .npy files with padding support."""
    def __init__(self, data_dir, split='train', patch_size=(96, 96, 96),
                 num_samples_per_volume=4, train_ratio=0.7):
        self.data_dir = data_dir
        self.patch_size = patch_size
        self.num_samples = num_samples_per_volume

        all_cases = sorted(set(
            f.replace('_image.npy', '').replace('_label.npy', '')
            for f in os.listdir(data_dir) if f.endswith('.npy')
        ))

        n_train = int(len(all_cases) * train_ratio)
        if split == 'train':
            self.cases = all_cases[:n_train]
        else:
            self.cases = all_cases[n_train:]

        print(f'BTCVDataset [{split}]: {len(self.cases)} volumes')

    def __len__(self):
        return len(self.cases) * self.num_samples

    def _pad_if_needed(self, image, label):
        """Pad volume to at least patch_size in each dimension."""
        pd, ph, pw = self.patch_size
        D, H, W = image.shape

        pad_d = max(0, pd - D)
        pad_h = max(0, ph - H)
        pad_w = max(0, pw - W)

        if pad_d > 0 or pad_h > 0 or pad_w > 0:
            image = np.pad(image,
                          ((0, pad_d), (0, pad_h), (0, pad_w)),
                          mode='constant', constant_values=0)
            label = np.pad(label,
                          ((0, pad_d), (0, pad_h), (0, pad_w)),
                          mode='constant', constant_values=0)
        return image, label

    def __getitem__(self, idx):
        case_idx = idx // self.num_samples
        case = self.cases[case_idx]

        image = np.load(os.path.join(self.data_dir, f'{case}_image.npy'))
        label = np.load(os.path.join(self.data_dir, f'{case}_label.npy'))

        # Pad if smaller than patch size
        image, label = self._pad_if_needed(image, label)

        D, H, W = image.shape
        pd, ph, pw = self.patch_size

        # Random crop
        d = np.random.randint(0, max(1, D - pd + 1))
        h = np.random.randint(0, max(1, H - ph + 1))
        w = np.random.randint(0, max(1, W - pw + 1))

        image_patch = image[d:d+pd, h:h+ph, w:w+pw].copy()
        label_patch = label[d:d+pd, h:h+ph, w:w+pw].copy()

        # To tensor
        image_tensor = torch.from_numpy(image_patch).float().unsqueeze(0)
        label_tensor = torch.from_numpy(label_patch).long()

        # Random augmentation
        if np.random.rand() > 0.5:
            image_tensor = torch.flip(image_tensor, dims=[1])
            label_tensor = torch.flip(label_tensor, dims=[0])
        if np.random.rand() > 0.5:
            image_tensor = torch.flip(image_tensor, dims=[2])
            label_tensor = torch.flip(label_tensor, dims=[1])

        return image_tensor, label_tensor


def get_btcv_loaders(data_dir, batch_size=2, patch_size=(96, 96, 96),
                     num_workers=4, train_ratio=0.7):
    """Get train and val dataloaders for BTCV."""
    train_ds = BTCVDataset(data_dir, 'train', patch_size,
                           num_samples_per_volume=4, train_ratio=train_ratio)
    val_ds = BTCVDataset(data_dir, 'val', patch_size,
                         num_samples_per_volume=2, train_ratio=train_ratio)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=True,
                              drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False,
                            num_workers=num_workers, pin_memory=True)

    return train_loader, val_loader
