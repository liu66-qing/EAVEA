"""
3D Shape Energy Model for TAVEA.
Adapted from PTTEA's ShapeEnergyModel to support 3D volumetric inputs
with anisotropic-aware architecture.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class ShapeEnergyModel3D(nn.Module):
    """
    3D patch-level energy model.
    Input: soft probability map [B, C, D, H, W]
    Output: patch-level energy map [B, 1, d, h, w]

    Supports anisotropic spacing via configurable z-axis stride.
    """
    def __init__(self, num_classes, patch_size=16, z_stride_factor=1):
        """
        Args:
            num_classes: number of segmentation classes (input channels)
            patch_size: spatial patch size for energy computation
            z_stride_factor: reduce z-axis stride by this factor for anisotropic data
                            e.g., z_stride_factor=2 means z-stride is half of xy-stride
        """
        super().__init__()
        self.num_classes = num_classes
        self.patch_size = patch_size
        self.z_stride_factor = z_stride_factor

        # 4 conv blocks with stride 2, reducing spatial dims by 16x
        # For anisotropic data, z-stride can be reduced
        z_s = max(1, 2 // z_stride_factor)  # z-stride for anisotropic

        self.features = nn.Sequential(
            # Block 1: [B, C, D, H, W] -> [B, 64, D/z_s, H/2, W/2]
            nn.Conv3d(num_classes, 64, kernel_size=5, stride=(z_s, 2, 2), padding=2),
            nn.LeakyReLU(0.2, inplace=True),

            # Block 2: -> [B, 128, D/z_s², H/4, W/4]
            nn.Conv3d(64, 128, kernel_size=5, stride=(z_s, 2, 2), padding=2),
            nn.BatchNorm3d(128),
            nn.LeakyReLU(0.2, inplace=True),

            # Block 3: -> [B, 256, D/z_s³, H/8, W/8]
            nn.Conv3d(128, 256, kernel_size=5, stride=(z_s, 2, 2), padding=2),
            nn.BatchNorm3d(256),
            nn.LeakyReLU(0.2, inplace=True),

            # Block 4: -> [B, 512, D/z_s⁴, H/16, W/16]
            nn.Conv3d(256, 512, kernel_size=5, stride=(z_s, 2, 2), padding=2),
            nn.BatchNorm3d(512),
            nn.LeakyReLU(0.2, inplace=True),
        )

        # Energy head: 1-channel output
        self.classifier_head = nn.Conv3d(512, 1, kernel_size=3, stride=1, padding=1)

    def forward(self, x):
        """
        Args:
            x: soft probability map [B, num_classes, D, H, W]
        Returns:
            energy map [B, 1, d, h, w] where d,h,w are reduced spatial dims
        """
        x = self.features(x)
        x = self.classifier_head(x)
        return x


class OrganConditionedEnergyModel3D(nn.Module):
    """
    Organ-conditioned 3D energy model.
    Receives organ class embedding to produce class-specific energy predictions.
    """
    def __init__(self, num_classes, num_organs, patch_size=16,
                 z_stride_factor=1, organ_embed_dim=64):
        super().__init__()
        self.num_classes = num_classes
        self.num_organs = num_organs
        self.organ_embed_dim = organ_embed_dim

        # Organ embedding
        self.organ_embedding = nn.Embedding(num_organs, organ_embed_dim)

        z_s = max(1, 2 // z_stride_factor)

        # Feature extractor (same as base)
        self.features = nn.Sequential(
            nn.Conv3d(num_classes, 64, kernel_size=5, stride=(z_s, 2, 2), padding=2),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv3d(64, 128, kernel_size=5, stride=(z_s, 2, 2), padding=2),
            nn.BatchNorm3d(128),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv3d(128, 256, kernel_size=5, stride=(z_s, 2, 2), padding=2),
            nn.BatchNorm3d(256),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv3d(256, 512, kernel_size=5, stride=(z_s, 2, 2), padding=2),
            nn.BatchNorm3d(512),
            nn.LeakyReLU(0.2, inplace=True),
        )

        # FiLM conditioning: organ embedding modulates features
        self.film_gamma = nn.Linear(organ_embed_dim, 512)
        self.film_beta = nn.Linear(organ_embed_dim, 512)

        # Energy head
        self.classifier_head = nn.Conv3d(512, 1, kernel_size=3, stride=1, padding=1)

    def forward(self, x, organ_ids=None):
        """
        Args:
            x: soft probability map [B, num_classes, D, H, W]
            organ_ids: organ class indices [B] (optional, for organ-specific energy)
        Returns:
            energy map [B, 1, d, h, w]
        """
        feat = self.features(x)

        if organ_ids is not None:
            emb = self.organ_embedding(organ_ids)  # [B, organ_embed_dim]
            gamma = self.film_gamma(emb).unsqueeze(-1).unsqueeze(-1).unsqueeze(-1) + 1.0
            beta = self.film_beta(emb).unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
            feat = gamma * feat + beta

        energy = self.classifier_head(feat)
        return energy
