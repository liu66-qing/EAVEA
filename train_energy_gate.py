"""
TAVEA Training Script: Train 3D Energy Model with GATE Ranking Objective.

Usage:
    python train_energy_gate.py --config configs/btcv_gate.json
"""
import argparse
import json
import os
import time
import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import numpy as np

from models.energy_3d import ShapeEnergyModel3D, OrganConditionedEnergyModel3D
from models.gate import GATERankingLoss, TopologyComputer


def configure_seg_model_for_adaptation(model):
    """Configure segmentation model: only BN affine params trainable."""
    model.train()
    for param in model.parameters():
        param.requires_grad = False
    for m in model.modules():
        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
            m.train()
            if m.weight is not None:
                m.weight.requires_grad = True
            if m.bias is not None:
                m.bias.requires_grad = True
    return model


def fgsm_perturbation(seg_model, x, epsilon=0.01):
    """
    Generate FGSM-perturbed predictions (from PTTEA).
    Perturbs input to create diverse training samples for energy model.
    """
    x_adv = x.clone().detach().requires_grad_(True)
    pred = seg_model(x_adv)
    loss = F.cross_entropy(pred, pred.argmax(dim=1))  # self-entropy
    loss.backward()
    perturbation = epsilon * x_adv.grad.sign()
    x_perturbed = x_adv + perturbation
    return x_perturbed.detach()


def compute_topology_targets_from_dataset(dataloader, num_classes):
    """
    Derive empirical topology statistics from training ground truth masks.
    Returns per-class Betti number distributions (median, 95% quantile range).
    """
    topo_computer = TopologyComputer(use_persistent_homology=False)
    class_betti = {f'class_{c}': {'b0_values': []} for c in range(1, num_classes)}

    print("Computing topology statistics from training set...")
    for batch_idx, (images, labels) in enumerate(dataloader):
        if batch_idx >= 50:  # sample 50 volumes for statistics
            break
        for c in range(1, num_classes):
            mask = (labels[0] == c).float()
            if mask.sum() < 10:
                continue
            betti = topo_computer.compute_betti_numbers(mask[0] if mask.dim() == 4 else mask)
            class_betti[f'class_{c}']['b0_values'].append(betti['b0'])

    # Compute statistics
    targets = {}
    for class_key, data in class_betti.items():
        if len(data['b0_values']) < 3:
            continue
        vals = np.array(data['b0_values'])
        targets[class_key] = {
            'b0_median': float(np.median(vals)),
            'b0_q95_range': float(np.percentile(vals, 97.5) - np.percentile(vals, 2.5)),
            'b0_std': float(np.std(vals)),
            'high_variance': bool(np.std(vals) > 2),
        }
    print(f"Topology targets computed for {len(targets)} classes")
    return targets


class EnergyTrainer:
    """
    Trains the 3D energy model with combined PTTEA loss + GATE ranking loss.
    """
    def __init__(self, config):
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        # Models
        self.energy_model = ShapeEnergyModel3D(
            num_classes=config['num_classes'],
            patch_size=config.get('patch_size_energy', 16),
            z_stride_factor=config.get('z_stride_factor', 1),
        ).to(self.device)

        # Segmentation model (frozen, loaded from checkpoint)
        self.seg_model = self._load_seg_model(config['seg_model_path'])

        # GATE ranking loss
        self.gate_loss = GATERankingLoss(
            margin=config.get('gate_margin', 0.1),
            epsilon=config.get('gate_epsilon', 0.5),
            alpha=config.get('gate_alpha', 0.01),
            topology_targets=None,  # set after computing from data
        )

        # Optimizer for energy model only
        self.optimizer = torch.optim.Adam(
            self.energy_model.parameters(),
            lr=config.get('lr', 1e-4),
            weight_decay=config.get('weight_decay', 1e-5),
        )

        # Loss weights
        self.beta = config.get('beta_gate', 1.0)  # weight for GATE ranking loss

    def _load_seg_model(self, path):
        """Load pre-trained segmentation model."""
        # Placeholder: replace with actual model loading
        # For now, use a simple 3D UNet from MONAI
        from monai.networks.nets import UNet
        model = UNet(
            spatial_dims=3,
            in_channels=1,
            out_channels=self.config['num_classes'],
            channels=(32, 64, 128, 256, 512),
            strides=(2, 2, 2, 2),
            norm='batch',
        ).to(self.device)

        if os.path.exists(path):
            ckpt = torch.load(path, map_location=self.device, weights_only=False)
            if 'model_state_dict' in ckpt:
                model.load_state_dict(ckpt['model_state_dict'])
            else:
                model.load_state_dict(ckpt)
            print(f"Loaded segmentation model from {path}")
        else:
            print(f"WARNING: seg model path {path} not found, using random init")

        model.eval()
        for p in model.parameters():
            p.requires_grad = False
        return model

    def train_epoch(self, dataloader, epoch):
        """Train one epoch with PTTEA + GATE losses."""
        self.energy_model.train()
        metrics = {
            'pttea_loss': 0, 'gate_loss': 0, 'total_loss': 0,
            'valid_pairs': 0, 'topo_improved': 0, 'num_batches': 0,
        }

        for batch_idx, (images, labels) in enumerate(dataloader):
            images = images.to(self.device)
            labels = labels.to(self.device)

            # --- PTTEA original loss ---
            # Get clean predictions
            with torch.no_grad():
                pred_clean = torch.softmax(self.seg_model(images), dim=1)

            # Get perturbed predictions (FGSM)
            images_pert = fgsm_perturbation(self.seg_model, images)
            with torch.no_grad():
                pred_pert = torch.softmax(self.seg_model(images_pert), dim=1)

            # Energy on clean (should be low) and perturbed (should be high)
            energy_clean = self.energy_model(pred_clean)
            energy_pert = self.energy_model(pred_pert)

            # PTTEA loss: clean=low energy, perturbed=high energy
            target_clean = torch.zeros_like(energy_clean)
            target_pert = torch.ones_like(energy_pert)
            pttea_loss = F.binary_cross_entropy_with_logits(
                energy_clean, target_clean
            ) + F.binary_cross_entropy_with_logits(
                energy_pert, target_pert
            )

            # --- GATE ranking loss ---
            gate_result = self.gate_loss(
                self.energy_model, self.seg_model, images, labels
            )
            gate_loss = gate_result['loss']

            # --- Combined loss ---
            total_loss = pttea_loss + self.beta * gate_loss

            self.optimizer.zero_grad()
            total_loss.backward()
            self.optimizer.step()

            # Track metrics
            metrics['pttea_loss'] += pttea_loss.item()
            metrics['gate_loss'] += gate_loss.item()
            metrics['total_loss'] += total_loss.item()
            metrics['valid_pairs'] += gate_result['num_valid_pairs']
            metrics['topo_improved'] += gate_result['topo_improved_frac']
            metrics['num_batches'] += 1

        # Average
        n = metrics['num_batches']
        if n > 0:
            for k in ['pttea_loss', 'gate_loss', 'total_loss']:
                metrics[k] /= n
            if metrics['valid_pairs'] > 0:
                metrics['topo_improved'] /= metrics['valid_pairs']

        return metrics

    def save_checkpoint(self, path, epoch, metrics):
        """Save energy model checkpoint."""
        torch.save({
            'epoch': epoch,
            'model_state_dict': self.energy_model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'config': self.config,
            'metrics': metrics,
            'topology_targets': self.gate_loss.topology_targets,
        }, path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='configs/btcv_gate.json')
    args = parser.parse_args()

    with open(args.config) as f:
        config = json.load(f)

    print(f"=== TAVEA Energy Training: {config.get('exp_name', 'unnamed')} ===")
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}")

    from dataset import get_btcv_loaders

    data_dir = config.get('data_dir', '/root/data/medical/btcv_full')
    train_loader, val_loader = get_btcv_loaders(
        data_dir, batch_size=config.get('batch_size', 1),
        patch_size=tuple(config.get('patch_size', [96, 96, 96])),
        num_workers=4,
    )

    trainer = EnergyTrainer(config)
    print(f"Energy model params: {sum(p.numel() for p in trainer.energy_model.parameters()):,}")

    # Compute topology targets from training data
    topology_targets = compute_topology_targets_from_dataset(
        train_loader, config['num_classes']
    )
    trainer.gate_loss.topology_targets = topology_targets

    # Training loop
    save_dir = config.get('save_dir', 'checkpoints')
    os.makedirs(save_dir, exist_ok=True)
    best_loss = float('inf')
    logs = []

    for epoch in range(1, config.get('epochs', 100) + 1):
        metrics = trainer.train_epoch(train_loader, epoch)
        logs.append({'epoch': epoch, **metrics})

        if epoch % 10 == 0 or epoch == 1:
            print(f"Epoch {epoch} | total={metrics['total_loss']:.4f} "
                  f"pttea={metrics['pttea_loss']:.4f} gate={metrics['gate_loss']:.4f} "
                  f"pairs={metrics['valid_pairs']} topo_imp={metrics['topo_improved']:.2f}")

        if metrics['total_loss'] < best_loss:
            best_loss = metrics['total_loss']
            trainer.save_checkpoint(
                os.path.join(save_dir, 'energy_gate_best.pth'), epoch, metrics
            )

    # Save final
    trainer.save_checkpoint(
        os.path.join(save_dir, 'energy_gate_final.pth'),
        config.get('epochs', 100), metrics
    )

    with open(os.path.join(save_dir, 'gate_train_log.json'), 'w') as f:
        json.dump(logs, f, indent=2)

    print(f"\nTAVEA GATE training complete. Best loss: {best_loss:.4f}")


if __name__ == '__main__':
    main()
