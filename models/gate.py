"""
GATE: Gradient-Aligned Topology Energy
Core training objective for TAVEA.

First-order ranking surrogate that trains the energy model so that
energy descent directions align with topology-improving directions.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import copy
from typing import Optional, Tuple


class TopologyComputer:
    """
    Computes discrete Betti numbers for 3D binary masks.
    Uses connected component analysis as efficient proxy.
    Full persistent homology via gudhi/scikit-tda for detailed analysis.
    """
    def __init__(self, use_persistent_homology=False):
        self.use_ph = use_persistent_homology
        if use_persistent_homology:
            try:
                import gudhi
                self.gudhi = gudhi
            except ImportError:
                print("WARNING: gudhi not installed, falling back to CC-based topology")
                self.use_ph = False

    def compute_betti_numbers(self, binary_mask: torch.Tensor) -> dict:
        """
        Compute Betti numbers for a 3D binary mask.

        Args:
            binary_mask: [D, H, W] binary tensor

        Returns:
            dict with 'b0' (connected components), 'b1' (tunnels), 'b2' (cavities)
        """
        import scipy.ndimage as ndi
        mask_np = binary_mask.cpu().numpy().astype(bool)

        # B0: connected components (foreground)
        labeled, b0 = ndi.label(mask_np)

        if self.use_ph:
            # Full persistent homology via cubical complex
            cc = self.gudhi.CubicalComplex(
                dimensions=mask_np.shape,
                top_dimensional_cells=(~mask_np).flatten().astype(float)
            )
            cc.compute_persistence()
            betti = cc.betti_numbers()
            return {
                'b0': betti[0] if len(betti) > 0 else 0,
                'b1': betti[1] if len(betti) > 1 else 0,
                'b2': betti[2] if len(betti) > 2 else 0,
            }
        else:
            # Lightweight: only B0 via connected components
            # B1, B2 approximated as 0 (fast mode)
            return {'b0': b0, 'b1': 0, 'b2': 0}

    def topology_loss(self, pred_probs: torch.Tensor, targets: dict,
                      threshold: float = 0.5) -> torch.Tensor:
        """
        Compute topology loss for a batch of predictions.

        Args:
            pred_probs: [B, C, D, H, W] soft predictions
            targets: dict with per-class topology statistics
                     {'class_i': {'b0_median': x, 'b0_q95_range': y, ...}}
            threshold: binarization threshold

        Returns:
            scalar topology loss (higher = more topological errors)
        """
        B, C, D, H, W = pred_probs.shape
        total_loss = 0.0
        count = 0

        for b in range(B):
            for c in range(1, C):  # skip background
                binary = (pred_probs[b, c] > threshold).float()
                if binary.sum() < 10:  # skip near-empty masks
                    continue

                betti = self.compute_betti_numbers(binary)
                class_key = f'class_{c}'

                if class_key in targets:
                    t = targets[class_key]
                    # Penalize deviation beyond 95% quantile range
                    b0_dev = max(0, abs(betti['b0'] - t['b0_median']) - t['b0_q95_range'])
                    total_loss += b0_dev

                    if 'b1_median' in t:  # only if not high-variance organ
                        b1_dev = max(0, abs(betti['b1'] - t['b1_median']) - t['b1_q95_range'])
                        total_loss += b1_dev
                    count += 1

        if count == 0:
            return torch.tensor(0.0, device=pred_probs.device)
        return torch.tensor(total_loss / count, device=pred_probs.device)


class GATERankingLoss(nn.Module):
    """
    GATE: Gradient-Aligned Topology Energy ranking loss.

    First-order ranking surrogate:
    1. Take one DETACHED energy-descent step on BN params
    2. Check if topology improved or worsened
    3. Train energy to rank accordingly (lower energy = better topology)

    No second-order gradients needed.
    """
    def __init__(self, margin: float = 0.1, epsilon: float = 0.5,
                 alpha: float = 0.01, topology_targets: Optional[dict] = None):
        """
        Args:
            margin: ranking loss margin
            epsilon: neutral band — skip pairs where |t1-t0| < epsilon
            alpha: learning rate for inner BN update step
            topology_targets: per-class topology statistics from training set
        """
        super().__init__()
        self.margin = margin
        self.epsilon = epsilon
        self.alpha = alpha
        self.topology_targets = topology_targets or {}
        self.topo_computer = TopologyComputer(use_persistent_homology=False)

    def get_bn_params(self, model: nn.Module):
        """Extract BatchNorm affine parameters (weight, bias)."""
        bn_params = []
        for m in model.modules():
            if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
                if m.weight is not None:
                    bn_params.append(m.weight)
                if m.bias is not None:
                    bn_params.append(m.bias)
        return bn_params

    def one_step_energy_descent(self, seg_model: nn.Module,
                                energy_model: nn.Module,
                                x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Take one detached energy-descent step on BN params.

        Args:
            seg_model: segmentation model (with BN params)
            energy_model: energy model E_φ
            x: input image [B, 1, D, H, W]

        Returns:
            pred_before: predictions before step [B, C, D, H, W]
            pred_after: predictions after step [B, C, D, H, W]
        """
        # Get current prediction
        seg_model.eval()
        with torch.no_grad():
            pred_before = torch.softmax(seg_model(x), dim=1)

        # Create temporary copy for inner step
        seg_model_tmp = copy.deepcopy(seg_model)
        seg_model_tmp.train()

        # Only BN params are trainable
        for param in seg_model_tmp.parameters():
            param.requires_grad = False
        bn_params = self.get_bn_params(seg_model_tmp)
        for p in bn_params:
            p.requires_grad = True

        # Forward through energy model
        pred_tmp = torch.softmax(seg_model_tmp(x), dim=1)
        energy = energy_model(pred_tmp)
        energy_scalar = energy.mean()

        # Compute gradient w.r.t. BN params
        grads = torch.autograd.grad(energy_scalar, bn_params,
                                     create_graph=False, allow_unused=True)

        # Take one descent step (DETACHED from energy model's computation graph)
        with torch.no_grad():
            for p, g in zip(bn_params, grads):
                if g is not None:
                    p.data -= self.alpha * g

        # Get prediction after step
        seg_model_tmp.eval()
        with torch.no_grad():
            pred_after = torch.softmax(seg_model_tmp(x), dim=1)

        del seg_model_tmp
        return pred_before, pred_after

    def forward(self, energy_model: nn.Module, seg_model: nn.Module,
                x: torch.Tensor, y_gt: Optional[torch.Tensor] = None) -> dict:
        """
        Compute GATE ranking loss.

        Args:
            energy_model: energy model E_φ (being trained)
            seg_model: frozen segmentation model
            x: input images [B, 1, D, H, W]
            y_gt: ground truth segmentation [B, D, H, W] (for topology computation)

        Returns:
            dict with 'loss', 'num_valid_pairs', 'topo_improved_frac'
        """
        # Step 1: Get predictions before and after energy descent
        pred_before, pred_after = self.one_step_energy_descent(
            seg_model, energy_model, x
        )

        # Step 2: Compute topology loss for both
        t0 = self.topo_computer.topology_loss(pred_before, self.topology_targets)
        t1 = self.topo_computer.topology_loss(pred_after, self.topology_targets)

        # Step 3: Check neutral band
        delta_topo = (t0 - t1).item()  # positive = topology improved

        if abs(delta_topo) < self.epsilon:
            # Neutral band: no ranking signal
            return {
                'loss': torch.tensor(0.0, device=x.device, requires_grad=True),
                'num_valid_pairs': 0,
                'topo_improved_frac': 0.0,
                'delta_topo': delta_topo,
            }

        # Step 4: Compute energy for both predictions (WITH gradient for E_φ)
        e_before = energy_model(pred_before.detach()).mean()
        e_after = energy_model(pred_after.detach()).mean()

        # Step 5: Ranking loss
        if delta_topo > 0:
            # Energy step improved topology → adapted should have LOWER energy
            loss = F.relu(e_after - e_before + self.margin)
        else:
            # Energy step worsened topology → original should have LOWER energy
            loss = F.relu(e_before - e_after + self.margin)

        topo_improved = 1.0 if delta_topo > 0 else 0.0

        return {
            'loss': loss,
            'num_valid_pairs': 1,
            'topo_improved_frac': topo_improved,
            'delta_topo': delta_topo,
        }
