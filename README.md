# TAVEA: Topology-Aligned Volumetric Energy Adaptation

Test-time adaptation for 3D medical image segmentation via topology-aware energy minimization.

## Method

TAVEA extends PTTEA (ICCV 2025) with **GATE** (Gradient-Aligned Topology Energy): a first-order ranking objective that trains the energy model so energy descent aligns with topology-correcting directions. At test time, adaptation is identical to PTTEA — minimize energy by updating BatchNorm parameters.

## Structure

```
train_seg_source.py      # Phase 1: Source segmentation model (DiceCE, 12 organs)
train_energy_pttea3d.py  # Phase 2a: PTTEA baseline energy model
train_energy_gate.py     # Phase 2b: GATE energy model (topology-aligned)
eval_tta_compare.py      # Phase 3: TTA evaluation (PTTEA vs TAVEA)
run_tavea.py             # Standalone TTA inference
models/                  # Energy model + GATE ranking loss
configs/                 # Experiment configs, frozen splits, label mapping
```

## Coordination

This repo uses a local-server split workflow. See `COORDINATION.md` for protocol.

- `SERVER_INSTRUCTIONS.md` — current task for server
- `SERVER_LOG.md` — execution log (append-only)
- `EXPERIMENT_STATUS.md` — progress tracker
