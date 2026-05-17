"""
3D PTTEA Baseline: Train energy model WITHOUT topology (standard PTTEA in 3D).
This serves as the baseline that TAVEA (with GATE) must beat.

Usage:
    python train_energy_pttea3d.py
"""
import os
import time
import json
import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from monai.networks.nets import UNet
from models.energy_3d import ShapeEnergyModel3D
from dataset import get_btcv_loaders


def fgsm_perturbation(seg_model, x, epsilon=0.01):
    """FGSM perturbation on input to create diverse energy training samples."""
    x_adv = x.clone().detach().requires_grad_(True)
    pred = seg_model(x_adv)
    # Use entropy as surrogate loss
    probs = torch.softmax(pred, dim=1)
    entropy = -(probs * torch.log(probs + 1e-8)).sum(dim=1).mean()
    entropy.backward()
    perturbation = epsilon * x_adv.grad.sign()
    return (x_adv + perturbation).detach()


def train_pttea3d():
    device = torch.device('cuda')

    config = {
        'exp_name': 'pttea3d_baseline',
        'data_dir': '/root/data/medical/btcv_full',
        'num_classes': 14,  # 13 organs + background (full BTCV)
        'batch_size': 2,
        'patch_size': (96, 96, 96),
        'epochs': 50,
        'lr': 1e-4,
        'weight_decay': 1e-5,
        'fgsm_epsilon': 0.01,
        'seg_model_path': '/root/TAVEA/checkpoints/seg_btcv_best.pth',
        'save_dir': '/root/TAVEA/checkpoints',
    }

    os.makedirs(config['save_dir'], exist_ok=True)

    # Load trained segmentation model (frozen)
    seg_model = UNet(
        spatial_dims=3, in_channels=1, out_channels=config['num_classes'],
        channels=(32, 64, 128, 256, 512), strides=(2, 2, 2, 2),
        norm='batch',
    ).to(device)

    ckpt = torch.load(config['seg_model_path'], map_location=device, weights_only=False)
    seg_model.load_state_dict(ckpt['model_state_dict'])
    seg_model.eval()
    for p in seg_model.parameters():
        p.requires_grad = False
    print(f"Loaded seg model (Dice={ckpt.get('best_dice', 'N/A')})")

    # Energy model (3D PTTEA baseline - no topology)
    energy_model = ShapeEnergyModel3D(
        num_classes=config['num_classes'],
        patch_size=16,
        z_stride_factor=1,
    ).to(device)
    print(f"Energy model: {sum(p.numel() for p in energy_model.parameters()):,} params")

    optimizer = torch.optim.Adam(energy_model.parameters(),
                                  lr=config['lr'], weight_decay=config['weight_decay'])

    # Data
    train_loader, val_loader = get_btcv_loaders(
        config['data_dir'], batch_size=config['batch_size'],
        patch_size=config['patch_size'], num_workers=4,
    )

    # Training loop: PTTEA objective (clean=low energy, perturbed=high energy)
    best_loss = float('inf')
    logs = []

    for epoch in range(1, config['epochs'] + 1):
        energy_model.train()
        epoch_loss = 0
        n_batches = 0

        for images, labels in train_loader:
            images = images.to(device)

            # Clean predictions (should have low energy)
            with torch.no_grad():
                pred_clean = torch.softmax(seg_model(images), dim=1)

            # Perturbed predictions (should have high energy)
            images_pert = fgsm_perturbation(seg_model, images, config['fgsm_epsilon'])
            with torch.no_grad():
                pred_pert = torch.softmax(seg_model(images_pert), dim=1)

            # Energy predictions
            energy_clean = energy_model(pred_clean)
            energy_pert = energy_model(pred_pert)

            # Binary classification: clean=0 (low energy), perturbed=1 (high energy)
            loss = F.binary_cross_entropy_with_logits(
                energy_clean, torch.zeros_like(energy_clean)
            ) + F.binary_cross_entropy_with_logits(
                energy_pert, torch.ones_like(energy_pert)
            )

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            n_batches += 1

        avg_loss = epoch_loss / max(n_batches, 1)
        logs.append({'epoch': epoch, 'loss': avg_loss})

        if epoch % 10 == 0:
            print(f"Epoch {epoch}/{config['epochs']} | Loss: {avg_loss:.4f}")

        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save({
                'epoch': epoch,
                'model_state_dict': energy_model.state_dict(),
                'config': config,
                'best_loss': best_loss,
            }, os.path.join(config['save_dir'], 'energy_pttea3d_best.pth'))

    # Save final
    torch.save({
        'epoch': config['epochs'],
        'model_state_dict': energy_model.state_dict(),
        'config': config,
    }, os.path.join(config['save_dir'], 'energy_pttea3d_final.pth'))

    with open(os.path.join(config['save_dir'], 'pttea3d_log.json'), 'w') as f:
        json.dump(logs, f, indent=2)

    print(f"\nPTTEA-3D training complete. Best loss: {best_loss:.4f}")


if __name__ == '__main__':
    train_pttea3d()
