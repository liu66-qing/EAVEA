# Server Instructions

**Last updated:** 2026-05-17 23:30 UTC+8
**Status:** SETUP PHASE

---

## Task 1: Environment Setup & Data Preparation

### 1.1 Environment Check

```bash
# Verify GPUs
nvidia-smi
# Expected: 2× RTX 4090, each ~24GB

# Verify Python environment
python3 --version
pip list | grep -E "torch|monai|gudhi|scipy|numpy"
# Required: torch>=2.0, monai>=1.3, scipy, numpy
# Install if missing:
pip install gudhi monai scipy numpy
```

### 1.2 Clone Repo

```bash
cd /root
git clone <REPO_URL> TAVEA
cd TAVEA
```

### 1.3 BTCV Data Verification

Data should be at `/root/data/medical/btcv_full/` (58 .npy files, 29 cases).

```bash
ls /root/data/medical/btcv_full/ | wc -l
# Expected: 58

python3 -c "
import numpy as np, os
d = '/root/data/medical/btcv_full'
files = sorted([f for f in os.listdir(d) if f.endswith('_label.npy')])
print(f'Cases: {len(files)}')
for f in files[:3]:
    lbl = np.load(os.path.join(d, f))
    classes = np.unique(lbl)
    print(f'  {f}: shape={lbl.shape}, classes={classes}')
"
```

If data missing: download and preprocess using `preprocess_btcv.py`.

### 1.4 AMOS Data Download

```bash
mkdir -p /root/data/medical/amos22
cd /root/data/medical/amos22

# Download AMOS22 from official source (Zenodo)
# URL: https://zenodo.org/records/7155725
# File: amos22.tar.gz (~15GB)
# If direct download slow, try:
wget -c "https://zenodo.org/records/7155725/files/amos22.zip" -O amos22.zip
unzip amos22.zip

# Verify structure
ls amos22/imagesTr/ | wc -l
ls amos22/labelsTr/ | wc -l
# Expected: 200 CT + 40 MRI training images/labels
```

### 1.5 AMOS Preprocessing

After download, run:
```bash
cd /root/TAVEA
python3 preprocess_amos.py
```

This will:
- Filter CT-only cases (skip MRI)
- Resample to 1.5×1.5×2.0mm
- CT window [-175, 250]
- Z-score normalize
- Save as .npy to `/root/data/medical/amos_processed/`

### 1.6 Log Results

After completing all steps, update `SERVER_LOG.md` with:
- GPU specs (exact model, VRAM)
- Python/torch/monai versions
- BTCV data status (num cases, num classes)
- AMOS download status
- Any errors encountered

Then: `git add SERVER_LOG.md && git commit -m "Task 1: env setup complete" && git push`

---

## Task 2: Source Model Training (Phase 1)

**DO NOT START until Task 1 is fully logged and pushed.**

Run 3 seeds in parallel on 2 GPUs:

```bash
# GPU 0: seed 42 and seed 456 (sequential)
CUDA_VISIBLE_DEVICES=0 nohup python3 train_seg_source.py --seed 42 > logs/seg_seed42.log 2>&1 &

# GPU 1: seed 123
CUDA_VISIBLE_DEVICES=1 nohup python3 train_seg_source.py --seed 123 > logs/seg_seed123.log 2>&1 &

# Monitor
watch -n 60 "tail -3 logs/seg_seed42.log; echo '---'; tail -3 logs/seg_seed123.log"
```

When seed 42 finishes on GPU 0, start seed 456:
```bash
CUDA_VISIBLE_DEVICES=0 nohup python3 train_seg_source.py --seed 456 > logs/seg_seed456.log 2>&1 &
```

**Success gate:** All 3 seeds achieve mean Dice ≥ 0.70 on source val (BTCV cases 19-21).

Log to `SERVER_LOG.md`:
- Per-seed best Dice, epoch reached, wall-clock time
- Final validation Dice per class per seed
- Any training issues

Then push.

---

## Task 3: Energy Model Training (Phase 2)

**DO NOT START until Task 2 passes success gate.**

Will be detailed after Task 2 results are reviewed.
