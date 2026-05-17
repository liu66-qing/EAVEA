"""
TAVEA Test-Time Adaptation Script.
Identical to PTTEA at test time: minimize energy by updating BN params.

Usage:
    python run_tavea.py --config configs/btcv_gate.json --checkpoint checkpoints/energy_gate.pth
"""
import argparse
import json
import os
import copy
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

from models.energy_3d import ShapeEnergyModel3D


def configure_model(model):
    """Configure model for test-time adaptation: only BN affine params."""
    model.train()
    for param in model.parameters():
        param.requires_grad = False
    for m in model.modules():
        if isinstance(m, (nn.BatchNorm3d, nn.BatchNorm2d, nn.BatchNorm1d)):
            m.train()
            if m.weight is not None:
                m.weight.requires_grad = True
            if m.bias is not None:
                m.bias.requires_grad = True
    return model


def compute_dice(pred, target, num_classes):
    """Compute per-class Dice score."""
    dice_scores = []
    for c in range(1, num_classes):  # skip background
        pred_c = (pred == c).float()
        target_c = (target == c).float()
        intersection = (pred_c * target_c).sum()
        union = pred_c.sum() + target_c.sum()
        if union == 0:
            dice_scores.append(1.0)  # both empty
        else:
            dice_scores.append((2 * intersection / union).item())
    return dice_scores


class TAVEAAdapter:
    """
    Test-time adaptation using trained GATE energy model.
    Procedure identical to PTTEA: minimize energy via BN param updates.
    """
    def __init__(self, seg_model, energy_model, config):
        self.seg_model_orig = copy.deepcopy(seg_model)
        self.energy_model = energy_model
        self.energy_model.eval()
        self.config = config

        self.num_iterations = config.get('num_iterations', 10)
        self.lr = config.get('adaptation_lr', 1e-3)
        self.energy_threshold = config.get('energy_threshold', None)  # for gating

    def adapt_single_volume(self, x):
        """
        Adapt segmentation model for a single test volume.

        Args:
            x: input volume [1, 1, D, H, W]

        Returns:
            adapted prediction [1, C, D, H, W]
        """
        # Reset model per sample (no continual adaptation)
        seg_model = copy.deepcopy(self.seg_model_orig)
        seg_model = configure_model(seg_model)

        # Get trainable BN params
        bn_params = [p for p in seg_model.parameters() if p.requires_grad]
        optimizer = torch.optim.Adam(bn_params, lr=self.lr)

        # Check initial energy for gating
        with torch.no_grad():
            pred_init = torch.softmax(seg_model(x), dim=1)
            energy_init = self.energy_model(pred_init).mean().item()

        # Energy gating: skip adaptation if energy already low
        if self.energy_threshold is not None and energy_init < self.energy_threshold:
            seg_model.eval()
            with torch.no_grad():
                return torch.softmax(seg_model(x), dim=1)

        # Adaptation loop: minimize energy
        for iteration in range(self.num_iterations):
            pred = torch.softmax(seg_model(x), dim=1)
            energy = self.energy_model(pred)
            loss = energy.mean()  # minimize energy

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        # Final prediction
        seg_model.eval()
        with torch.no_grad():
            pred_final = torch.softmax(seg_model(x), dim=1)

        return pred_final

    def adapt_sliding_window(self, x, patch_size=(96, 96, 96),
                             overlap=0.5):
        """
        Sliding window adaptation for large volumes.
        Adapts BN params using energy from overlapping patches.

        Args:
            x: full volume [1, 1, D_full, H_full, W_full]
            patch_size: adaptation patch size
            overlap: overlap fraction between patches

        Returns:
            full volume prediction
        """
        _, _, D, H, W = x.shape
        pd, ph, pw = patch_size
        stride = [int(p * (1 - overlap)) for p in patch_size]

        # Reset model
        seg_model = copy.deepcopy(self.seg_model_orig)
        seg_model = configure_model(seg_model)
        bn_params = [p for p in seg_model.parameters() if p.requires_grad]
        optimizer = torch.optim.Adam(bn_params, lr=self.lr)

        # Collect patches for energy computation
        for iteration in range(self.num_iterations):
            total_energy = 0
            n_patches = 0

            for d in range(0, max(1, D - pd + 1), stride[0]):
                for h in range(0, max(1, H - ph + 1), stride[1]):
                    for w in range(0, max(1, W - pw + 1), stride[2]):
                        patch = x[:, :, d:d+pd, h:h+ph, w:w+pw]
                        pred_patch = torch.softmax(seg_model(patch), dim=1)
                        energy = self.energy_model(pred_patch)
                        total_energy = total_energy + energy.mean()
                        n_patches += 1

            if n_patches > 0:
                avg_energy = total_energy / n_patches
                optimizer.zero_grad()
                avg_energy.backward()
                optimizer.step()

        # Final prediction (full volume, sliding window inference)
        seg_model.eval()
        pred_full = torch.zeros(1, self.config['num_classes'], D, H, W,
                                device=x.device)
        count = torch.zeros(1, 1, D, H, W, device=x.device)

        with torch.no_grad():
            for d in range(0, max(1, D - pd + 1), stride[0]):
                for h in range(0, max(1, H - ph + 1), stride[1]):
                    for w in range(0, max(1, W - pw + 1), stride[2]):
                        patch = x[:, :, d:d+pd, h:h+ph, w:w+pw]
                        pred_patch = torch.softmax(seg_model(patch), dim=1)
                        pred_full[:, :, d:d+pd, h:h+ph, w:w+pw] += pred_patch
                        count[:, :, d:d+pd, h:h+ph, w:w+pw] += 1

        pred_full = pred_full / count.clamp(min=1)
        return pred_full


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, required=True)
    parser.add_argument('--energy_ckpt', type=str, required=True)
    parser.add_argument('--seg_ckpt', type=str, required=True)
    parser.add_argument('--output_dir', type=str, default='results')
    args = parser.parse_args()

    with open(args.config) as f:
        config = json.load(f)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"=== TAVEA Test-Time Adaptation ===")
    print(f"Device: {device}")

    # Load models
    from monai.networks.nets import UNet
    seg_model = UNet(
        spatial_dims=3, in_channels=1,
        out_channels=config['num_classes'],
        channels=(32, 64, 128, 256, 512), strides=(2, 2, 2, 2),
        norm='batch',
    ).to(device)
    seg_ckpt = torch.load(args.seg_ckpt, map_location=device)
    seg_model.load_state_dict(seg_ckpt['model_state_dict']
                              if 'model_state_dict' in seg_ckpt else seg_ckpt)

    energy_model = ShapeEnergyModel3D(
        num_classes=config['num_classes'],
        patch_size=config.get('patch_size_energy', 16),
        z_stride_factor=config.get('z_stride_factor', 1),
    ).to(device)
    energy_ckpt = torch.load(args.energy_ckpt, map_location=device)
    energy_model.load_state_dict(energy_ckpt['model_state_dict'])

    # Create adapter
    adapter = TAVEAAdapter(seg_model, energy_model, config)

    print(f"Models loaded. Ready for adaptation.")
    print(f"  Seg model params: {sum(p.numel() for p in seg_model.parameters()):,}")
    print(f"  Energy model params: {sum(p.numel() for p in energy_model.parameters()):,}")
    print(f"  Adaptation iterations: {adapter.num_iterations}")
    print(f"  Energy gating: {'ON' if adapter.energy_threshold else 'OFF'}")


if __name__ == '__main__':
    main()
