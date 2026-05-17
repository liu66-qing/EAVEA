#!/bin/bash
# Download datasets for TAVEA experiments
# Run on GPU server: bash scripts/download_data.sh

export PATH=/root/miniconda3/bin:$PATH
DATA_DIR="/root/data"

echo "=== TAVEA Dataset Download Script ==="

# 1. BTCV - Already available at /root/data/medical/btcv_preprocessed
echo "[BTCV] Already available at $DATA_DIR/medical/btcv_preprocessed"
echo "  30 cases, 8 organs + background, preprocessed .npy format"

# 2. BraTS (Medical Segmentation Decathlon Task01)
# ~7GB, use proxy for China servers
echo ""
echo "[BraTS] Downloading via proxy..."
mkdir -p $DATA_DIR/brats
BRATS_URL="https://ghfast.top/https://github.com/neheller/kits19/releases/download/v0.0.1/Task01_BrainTumour.tar"
# Alternative: direct from MSD
BRATS_URL_DIRECT="https://msd-for-monai.s3-us-west-2.amazonaws.com/Task01_BrainTumour.tar"

# Try proxy first, fallback to direct
if command -v aria2c &> /dev/null; then
    echo "Using aria2c for faster download..."
    aria2c -x 16 -s 16 -d $DATA_DIR/brats -o Task01_BrainTumour.tar "$BRATS_URL_DIRECT"
else
    wget -c -O $DATA_DIR/brats/Task01_BrainTumour.tar "$BRATS_URL_DIRECT"
fi

if [ -f "$DATA_DIR/brats/Task01_BrainTumour.tar" ]; then
    echo "Extracting BraTS..."
    tar -xf $DATA_DIR/brats/Task01_BrainTumour.tar -C $DATA_DIR/brats/
    echo "[BraTS] Done!"
fi

# 3. M&M (Multi-Centre, Multi-Vendor & Multi-Disease Cardiac MRI)
# Requires registration at https://www.ub.edu/mnms/
echo ""
echo "[M&M] Requires manual registration:"
echo "  1. Register at https://www.ub.edu/mnms/"
echo "  2. Download the dataset"
echo "  3. Place in $DATA_DIR/mnm/"
echo "  Alternative: Use ACDC from MONAI (similar cardiac MRI)"

# 3b. ACDC as M&M alternative (available via MONAI)
echo ""
echo "[ACDC] Downloading via MONAI..."
python -c "
from monai.apps import download_and_extract
import os
output_dir = '$DATA_DIR/acdc'
os.makedirs(output_dir, exist_ok=True)
# ACDC is available from the Medical Segmentation Decathlon
url = 'https://humanheart-project.creatis.insa-lyon.fr/database/api/v1/folder/637218e573e9f0047faa00fc/download'
try:
    download_and_extract(url, output_dir=output_dir)
    print('[ACDC] Download complete!')
except Exception as e:
    print(f'[ACDC] Download failed: {e}')
    print('  Manual download: https://www.creatis.insa-lyon.fr/Challenge/acdc/')
"

echo ""
echo "=== Download Summary ==="
echo "BTCV: READY (preprocessed)"
echo "BraTS: Check $DATA_DIR/brats/"
echo "M&M/ACDC: Check $DATA_DIR/acdc/ or register for M&M"
