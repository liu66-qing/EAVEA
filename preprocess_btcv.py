"""
Preprocess full BTCV (13 organs + background = 14 classes) from NIfTI.
Resamples to 1.5x1.5x2.0mm, CT abdomen windowing, z-score normalization.
"""
import os
import numpy as np
import nibabel as nib
from scipy.ndimage import zoom


def preprocess_btcv():
    nifti_dir = '/root/data/medical/btcv_nifti/RawData/Training'
    output_dir = '/root/data/medical/btcv_full'
    os.makedirs(output_dir, exist_ok=True)

    label_dir = os.path.join(nifti_dir, 'label')
    img_dir = os.path.join(nifti_dir, 'img')

    label_files = sorted(os.listdir(label_dir))
    print(f'Found {len(label_files)} label files')

    for lf in label_files:
        case_id = lf.replace('label', '').replace('.nii.gz', '')
        img_file = f'img{case_id}.nii.gz'
        img_path = os.path.join(img_dir, img_file)
        label_path = os.path.join(label_dir, lf)

        if not os.path.exists(img_path):
            print(f'  WARNING: {img_file} not found, skipping')
            continue

        print(f'Processing case {case_id}...', end=' ')

        # Load
        img_nii = nib.load(img_path)
        lbl_nii = nib.load(label_path)
        img_data = img_nii.get_fdata().astype(np.float32)
        lbl_data = lbl_nii.get_fdata().astype(np.int64)
        spacing = np.array(img_nii.header.get_zooms(), dtype=np.float64)

        # Resample to target spacing
        target_spacing = np.array([1.5, 1.5, 2.0])
        scale_factors = spacing / target_spacing

        img_resampled = zoom(img_data, scale_factors, order=3)
        lbl_resampled = zoom(lbl_data, scale_factors, order=0)

        # CT abdomen windowing [-175, 250] HU
        img_resampled = np.clip(img_resampled, -175, 250)
        # Z-score normalization
        img_resampled = (img_resampled - img_resampled.mean()) / (img_resampled.std() + 1e-8)

        # Verify
        unique_labels = np.unique(lbl_resampled)

        # Save
        np.save(os.path.join(output_dir, f'case{case_id}_image.npy'), img_resampled.astype(np.float32))
        np.save(os.path.join(output_dir, f'case{case_id}_label.npy'), lbl_resampled.astype(np.int64))
        print(f'shape={img_resampled.shape}, classes={len(unique_labels)}')

    final_files = [f for f in os.listdir(output_dir) if f.endswith('.npy')]
    print(f'\nDone! {len(final_files)} files in {output_dir}')


if __name__ == '__main__':
    preprocess_btcv()
