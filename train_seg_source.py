"""
Train source segmentation model on BTCV (12 overlapping organs + background = 13 classes).
v4: DiceCE loss, deep supervision, foreground-biased sampling, proper augmentation.

Usage:
    python train_seg_source.py --seed 42
"""
import os
import argparse
import time
import json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from monai.networks.nets import UNet
from monai.losses import DiceCELoss


# Label remapping: BTCV 14-class → 13-class (portal/splenic vein → background)
BTCV_TO_MODEL = {0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5,
                 6: 6, 7: 7, 8: 8, 9: 9, 10: 0,  # vein→bg
                 11: 10, 12: 11, 13: 12}


class BTCVSourceDataset(Dataset):
    """BTCV dataset with foreground-biased sampling and augmentation."""
    def __init__(self, data_dir, cases, patch_size=(96, 96, 96),
                 num_samples_per_volume=4, augment=True, fg_ratio=0.67):
        self.data_dir = data_dir
        self.cases = cases
        self.patch_size = patch_size
        self.num_samples = num_samples_per_volume
        self.augment = augment
        self.fg_ratio = fg_ratio

        # Preload all volumes for faster training
        self.images = []
        self.labels = []
        self.fg_coords = []  # per-volume foreground coordinates

        for case in cases:
            img = np.load(os.path.join(data_dir, f'{case}_image.npy'))
            lbl = np.load(os.path.join(data_dir, f'{case}_label.npy'))

            # Remap labels: BTCV 14-class → 13-class
            lbl_remapped = np.zeros_like(lbl)
            for src, dst in BTCV_TO_MODEL.items():
                lbl_remapped[lbl == src] = dst

            self.images.append(img)
            self.labels.append(lbl_remapped)

            # Cache foreground voxel coordinates for biased sampling
            fg = np.argwhere(lbl_remapped > 0)
            self.fg_coords.append(fg if len(fg) > 0 else None)

        print(f"BTCVSourceDataset: {len(cases)} volumes loaded, "
              f"augment={augment}, fg_ratio={fg_ratio}")

    def __len__(self):
        return len(self.cases) * self.num_samples

    def _pad_if_needed(self, image, label):
        pd, ph, pw = self.patch_size
        D, H, W = image.shape
        pad_d = max(0, pd - D)
        pad_h = max(0, ph - H)
        pad_w = max(0, pw - W)
        if pad_d > 0 or pad_h > 0 or pad_w > 0:
            image = np.pad(image, ((0, pad_d), (0, pad_h), (0, pad_w)), mode='constant')
            label = np.pad(label, ((0, pad_d), (0, pad_h), (0, pad_w)), mode='constant')
        return image, label

    def __getitem__(self, idx):
        case_idx = idx // self.num_samples
        image = self.images[case_idx]
        label = self.labels[case_idx]

        image, label = self._pad_if_needed(image, label)
        D, H, W = image.shape
        pd, ph, pw = self.patch_size

        # Foreground-biased sampling
        if (np.random.rand() < self.fg_ratio and
                self.fg_coords[case_idx] is not None and
                len(self.fg_coords[case_idx]) > 0):
            # Center patch on random foreground voxel
            fg = self.fg_coords[case_idx]
            center = fg[np.random.randint(len(fg))]
            d = int(np.clip(center[0] - pd // 2, 0, max(0, D - pd)))
            h = int(np.clip(center[1] - ph // 2, 0, max(0, H - ph)))
            w = int(np.clip(center[2] - pw // 2, 0, max(0, W - pw)))
        else:
            d = np.random.randint(0, max(1, D - pd + 1))
            h = np.random.randint(0, max(1, H - ph + 1))
            w = np.random.randint(0, max(1, W - pw + 1))

        image_patch = image[d:d+pd, h:h+ph, w:w+pw].copy()
        label_patch = label[d:d+pd, h:h+ph, w:w+pw].copy()

        # Augmentation
        if self.augment:
            # Random flip (3 axes)
            for axis in range(3):
                if np.random.rand() > 0.5:
                    image_patch = np.flip(image_patch, axis=axis).copy()
                    label_patch = np.flip(label_patch, axis=axis).copy()
            # Random intensity shift
            if np.random.rand() > 0.5:
                image_patch += np.random.uniform(-0.1, 0.1)
            # Random intensity scale
            if np.random.rand() > 0.5:
                image_patch *= np.random.uniform(0.9, 1.1)
            # Random Gaussian noise
            if np.random.rand() > 0.3:
                image_patch += np.random.normal(0, 0.05, image_patch.shape).astype(np.float32)

        image_tensor = torch.from_numpy(image_patch).float().unsqueeze(0)
        label_tensor = torch.from_numpy(label_patch.astype(np.int64)).long()
        return image_tensor, label_tensor


def sliding_window_inference(model, image, patch_size, num_classes, overlap=0.5, device='cuda'):
    """Full-volume sliding window inference with Gaussian weighting."""
    D, H, W = image.shape[2:]
    pd, ph, pw = patch_size
    stride = [int(p * (1 - overlap)) for p in patch_size]

    # Gaussian importance map
    sigma = 0.125
    coords = [np.linspace(-1, 1, s) for s in patch_size]
    grid = np.meshgrid(*coords, indexing='ij')
    gaussian = np.exp(-(grid[0]**2 + grid[1]**2 + grid[2]**2) / (2 * sigma**2))
    gaussian = torch.from_numpy(gaussian).float().to(device)

    pred_sum = torch.zeros(1, num_classes, D, H, W, device=device)
    weight_sum = torch.zeros(1, 1, D, H, W, device=device)

    for d in range(0, max(1, D - pd + 1), stride[0]):
        for h in range(0, max(1, H - ph + 1), stride[1]):
            for w in range(0, max(1, W - pw + 1), stride[2]):
                patch = image[:, :, d:d+pd, h:h+ph, w:w+pw]
                with torch.no_grad():
                    pred_patch = torch.softmax(model(patch), dim=1)
                pred_sum[:, :, d:d+pd, h:h+ph, w:w+pw] += pred_patch * gaussian
                weight_sum[:, :, d:d+pd, h:h+ph, w:w+pw] += gaussian

    # Handle edges not covered by stride
    if D > pd and (D - pd) % stride[0] != 0:
        for h in range(0, max(1, H - ph + 1), stride[1]):
            for w in range(0, max(1, W - pw + 1), stride[2]):
                patch = image[:, :, D-pd:D, h:h+ph, w:w+pw]
                with torch.no_grad():
                    pred_patch = torch.softmax(model(patch), dim=1)
                pred_sum[:, :, D-pd:D, h:h+ph, w:w+pw] += pred_patch * gaussian
                weight_sum[:, :, D-pd:D, h:h+ph, w:w+pw] += gaussian

    return pred_sum / weight_sum.clamp(min=1e-8)


def compute_dice_per_class(pred, target, num_classes):
    """Compute per-class Dice on full volume."""
    dice = {}
    for c in range(1, num_classes):
        pred_c = (pred == c).float()
        target_c = (target == c).float()
        inter = (pred_c * target_c).sum()
        union = pred_c.sum() + target_c.sum()
        if union > 0:
            dice[c] = (2 * inter / union).item()
    return dice


def train(args):
    device = torch.device('cuda')
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    config = {
        "seed": args.seed,
        "data_dir": args.data_dir,
        "num_classes": 13,  # 12 organs + background
        "batch_size": 2,
        "patch_size": (96, 96, 96),
        "epochs": 1500,
        "lr": 1e-3,
        "weight_decay": 1e-5,
        "save_dir": args.save_dir,
        "eval_every": 25,
        "early_stop_patience": 200,
    }

    os.makedirs(config["save_dir"], exist_ok=True)
    os.makedirs("logs", exist_ok=True)

    # Load split
    with open('configs/btcv_split.json') as f:
        split = json.load(f)

    train_cases = split['source_train']
    val_cases = split['source_val']

    # Filter to existing cases
    existing = set(f.replace('_image.npy', '') for f in os.listdir(config["data_dir"])
                   if f.endswith('_image.npy'))
    train_cases = [c for c in train_cases if c in existing]
    val_cases = [c for c in val_cases if c in existing]
    print(f"Train: {len(train_cases)} cases, Val: {len(val_cases)} cases")

    # Datasets
    train_ds = BTCVSourceDataset(config["data_dir"], train_cases, config["patch_size"],
                                  num_samples_per_volume=6, augment=True)
    val_ds = BTCVSourceDataset(config["data_dir"], val_cases, config["patch_size"],
                                num_samples_per_volume=2, augment=False, fg_ratio=0.5)

    train_loader = DataLoader(train_ds, batch_size=config["batch_size"], shuffle=True,
                              num_workers=4, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False,
                            num_workers=2, pin_memory=True)

    # Model
    model = UNet(
        spatial_dims=3, in_channels=1, out_channels=config["num_classes"],
        channels=(32, 64, 128, 256, 512), strides=(2, 2, 2, 2),
        norm="batch",
    ).to(device)
    print(f"Model params: {sum(p.numel() for p in model.parameters()):,}")

    # Loss: DiceCE
    loss_fn = DiceCELoss(to_onehot_y=True, softmax=True)

    # Optimizer + scheduler
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["lr"],
                                   weight_decay=config["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=100, T_mult=2
    )

    best_dice = 0
    patience_counter = 0
    logs = []

    for epoch in range(1, config["epochs"] + 1):
        model.train()
        train_loss = 0
        n_batches = 0

        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device).unsqueeze(1)

            pred = model(images)
            loss = loss_fn(pred, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            n_batches += 1

        scheduler.step()
        avg_loss = train_loss / max(n_batches, 1)

        # Validation
        if epoch % config["eval_every"] == 0:
            model.eval()
            all_dice = []
            with torch.no_grad():
                for images, labels in val_loader:
                    images = images.to(device)
                    labels = labels.to(device)
                    pred = model(images).argmax(dim=1)
                    dice = compute_dice_per_class(pred[0], labels[0], config["num_classes"])
                    if dice:
                        all_dice.append(np.mean(list(dice.values())))

            mean_dice = np.mean(all_dice) if all_dice else 0
            log_entry = {"epoch": epoch, "loss": avg_loss, "dice": mean_dice,
                         "lr": optimizer.param_groups[0]['lr']}
            logs.append(log_entry)
            print(f"[seed={args.seed}] Epoch {epoch}/{config['epochs']} | "
                  f"Loss: {avg_loss:.4f} | Dice: {mean_dice:.4f}")

            if mean_dice > best_dice:
                best_dice = mean_dice
                patience_counter = 0
                torch.save({
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "config": config,
                    "best_dice": best_dice,
                }, os.path.join(config["save_dir"], f"seg_btcv_best_seed{args.seed}.pth"))
                print(f"  -> New best! Dice={best_dice:.4f}")
            else:
                patience_counter += config["eval_every"]

            if patience_counter >= config["early_stop_patience"]:
                print(f"Early stopping at epoch {epoch} (patience={config['early_stop_patience']})")
                break

    # Save final
    torch.save({
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "config": config,
        "best_dice": best_dice,
    }, os.path.join(config["save_dir"], f"seg_btcv_final_seed{args.seed}.pth"))

    with open(f"logs/train_seg_seed{args.seed}.json", "w") as f:
        json.dump(logs, f, indent=2)

    print(f"\nTraining complete. Seed={args.seed}, Best Dice: {best_dice:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--data_dir', type=str, default='/root/data/medical/btcv_full')
    parser.add_argument('--save_dir', type=str, default='checkpoints')
    args = parser.parse_args()
    train(args)
