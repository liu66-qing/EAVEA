"""
Compare PTTEA vs TAVEA (GATE) test-time adaptation on BTCV validation set.
Evaluates: No-TTA baseline, PTTEA-TTA, TAVEA-TTA.

Usage:
    python eval_tta_compare.py
"""
import os
import json
import copy
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from monai.networks.nets import UNet
from models.energy_3d import ShapeEnergyModel3D
from dataset import get_btcv_loaders


def configure_model(model):
    """Configure model for TTA: only BN affine params trainable."""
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
    for c in range(1, num_classes):
        pred_c = (pred == c).float()
        target_c = (target == c).float()
        intersection = (pred_c * target_c).sum()
        union = pred_c.sum() + target_c.sum()
        if union == 0:
            dice_scores.append(float('nan'))
        else:
            dice_scores.append((2 * intersection / union).item())
    return dice_scores


def tta_adapt(seg_model_orig, energy_model, x, num_iterations=10, lr=1e-3):
    """
    Run TTA: minimize energy by updating BN params.
    Returns adapted prediction.
    """
    seg_model = copy.deepcopy(seg_model_orig)
    seg_model = configure_model(seg_model)

    bn_params = [p for p in seg_model.parameters() if p.requires_grad]
    if len(bn_params) == 0:
        seg_model.eval()
        with torch.no_grad():
            return torch.softmax(seg_model(x), dim=1)

    optimizer = torch.optim.Adam(bn_params, lr=lr)

    for _ in range(num_iterations):
        pred = torch.softmax(seg_model(x), dim=1)
        energy = energy_model(pred).mean()
        optimizer.zero_grad()
        energy.backward()
        optimizer.step()

    seg_model.eval()
    with torch.no_grad():
        return torch.softmax(seg_model(x), dim=1)


def evaluate():
    device = torch.device('cuda')
    num_classes = 14
    num_iterations = 10
    adaptation_lr = 1e-3

    # Load segmentation model
    seg_model = UNet(
        spatial_dims=3, in_channels=1, out_channels=num_classes,
        channels=(32, 64, 128, 256, 512), strides=(2, 2, 2, 2),
        norm='batch',
    ).to(device)
    ckpt = torch.load('checkpoints/seg_btcv_best.pth', map_location=device,
                      weights_only=False)
    seg_model.load_state_dict(ckpt['model_state_dict'])
    print(f"Seg model loaded (Dice={ckpt.get('best_dice', 'N/A')})")

    # Load PTTEA energy model
    energy_pttea = ShapeEnergyModel3D(
        num_classes=num_classes, patch_size=16, z_stride_factor=1,
    ).to(device)
    ckpt_pttea = torch.load('checkpoints/energy_pttea3d_best.pth',
                            map_location=device, weights_only=False)
    energy_pttea.load_state_dict(ckpt_pttea['model_state_dict'])
    energy_pttea.eval()
    print(f"PTTEA energy loaded (loss={ckpt_pttea.get('best_loss', 'N/A')})")

    # Load GATE energy model
    energy_gate = ShapeEnergyModel3D(
        num_classes=num_classes, patch_size=16, z_stride_factor=1,
    ).to(device)
    ckpt_gate = torch.load('checkpoints/energy_gate_best.pth',
                           map_location=device, weights_only=False)
    energy_gate.load_state_dict(ckpt_gate['model_state_dict'])
    energy_gate.eval()
    print(f"GATE energy loaded (loss={ckpt_gate['metrics']['total_loss']:.4f})")

    # Validation data
    _, val_loader = get_btcv_loaders(
        '/root/data/medical/btcv_full', batch_size=1,
        patch_size=(96, 96, 96), num_workers=2,
    )

    # Evaluate three conditions
    results = {'no_tta': [], 'pttea_tta': [], 'gate_tta': []}

    for idx, (images, labels) in enumerate(val_loader):
        images = images.to(device)
        labels = labels.to(device)

        # 1. No TTA (baseline)
        seg_model.eval()
        with torch.no_grad():
            pred_no_tta = torch.softmax(seg_model(images), dim=1)
        pred_cls = pred_no_tta.argmax(dim=1)
        dice_no_tta = compute_dice(pred_cls[0], labels[0], num_classes)
        results['no_tta'].append(dice_no_tta)

        # 2. PTTEA TTA
        pred_pttea = tta_adapt(seg_model, energy_pttea, images,
                               num_iterations, adaptation_lr)
        pred_cls = pred_pttea.argmax(dim=1)
        dice_pttea = compute_dice(pred_cls[0], labels[0], num_classes)
        results['pttea_tta'].append(dice_pttea)

        # 3. GATE TTA (TAVEA)
        pred_gate = tta_adapt(seg_model, energy_gate, images,
                              num_iterations, adaptation_lr)
        pred_cls = pred_gate.argmax(dim=1)
        dice_gate = compute_dice(pred_cls[0], labels[0], num_classes)
        results['gate_tta'].append(dice_gate)

        # Per-sample summary
        mean_no = np.nanmean(dice_no_tta)
        mean_pt = np.nanmean(dice_pttea)
        mean_gt = np.nanmean(dice_gate)
        print(f"Sample {idx+1}/{len(val_loader)}: "
              f"NoTTA={mean_no:.4f} PTTEA={mean_pt:.4f} GATE={mean_gt:.4f}")

    # Aggregate results
    print("\n" + "="*60)
    print("FINAL RESULTS (mean Dice per class, excluding NaN)")
    print("="*60)

    organ_names = ['Spleen', 'RKidney', 'LKidney', 'Gallbladder', 'Esophagus',
                   'Liver', 'Stomach', 'Aorta', 'IVC', 'Vein', 'Pancreas',
                   'RAG', 'LAG']

    summary = {}
    for method in ['no_tta', 'pttea_tta', 'gate_tta']:
        arr = np.array(results[method])  # [N_samples, 13]
        class_means = np.nanmean(arr, axis=0)
        summary[method] = {
            'per_class': {organ_names[i]: float(class_means[i])
                          for i in range(len(organ_names))},
            'mean_dice': float(np.nanmean(class_means)),
        }
        print(f"\n{method}: mean_dice = {summary[method]['mean_dice']:.4f}")
        for i, name in enumerate(organ_names):
            print(f"  {name:12s}: {class_means[i]:.4f}")

    # Save results
    os.makedirs('results', exist_ok=True)
    with open('results/tta_comparison.json', 'w') as f:
        json.dump(summary, f, indent=2)

    # Delta analysis
    print("\n" + "="*60)
    print("DELTA ANALYSIS (vs No-TTA baseline)")
    print("="*60)
    delta_pttea = summary['pttea_tta']['mean_dice'] - summary['no_tta']['mean_dice']
    delta_gate = summary['gate_tta']['mean_dice'] - summary['no_tta']['mean_dice']
    delta_gate_vs_pttea = summary['gate_tta']['mean_dice'] - summary['pttea_tta']['mean_dice']
    print(f"PTTEA vs NoTTA: {delta_pttea:+.4f}")
    print(f"GATE  vs NoTTA: {delta_gate:+.4f}")
    print(f"GATE  vs PTTEA: {delta_gate_vs_pttea:+.4f}")

    print("\nDone.")


if __name__ == '__main__':
    evaluate()
