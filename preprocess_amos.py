"""
Preprocess AMOS22 CT data for TAVEA experiments.
Filters CT-only, resamples, normalizes, saves as .npy.

Usage:
    python preprocess_amos.py [--raw_dir /path/to/amos22] [--out_dir /path/to/output]
"""
import os
import argparse
import numpy as np
import nibabel as nib
from scipy.ndimage import zoom


def resample_volume(volume, original_spacing, target_spacing=(1.5, 1.5, 2.0), order=1):
    """Resample volume to target spacing."""
    scale = [o / t for o, t in zip(original_spacing, target_spacing)]
    return zoom(volume, scale, order=order)


def preprocess_ct(image, label, spacing, target_spacing=(1.5, 1.5, 2.0)):
    """Full preprocessing pipeline for one CT volume."""
    # Resample
    image = resample_volume(image, spacing, target_spacing, order=3)
    label = resample_volume(label, spacing, target_spacing, order=0)

    # CT windowing [-175, 250]
    image = np.clip(image, -175, 250)

    # Z-score normalization
    mask = image > -175
    if mask.sum() > 0:
        mean_val = image[mask].mean()
        std_val = image[mask].std()
        image = (image - mean_val) / (std_val + 1e-8)
    else:
        image = (image - image.mean()) / (image.std() + 1e-8)

    return image.astype(np.float32), label.astype(np.int8)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--raw_dir', type=str, default='/root/data/medical/amos22')
    parser.add_argument('--out_dir', type=str, default='/root/data/medical/amos_processed')
    parser.add_argument('--target_spacing', type=float, nargs=3, default=[1.5, 1.5, 2.0])
    args = parser.parse_args()

    images_dir = os.path.join(args.raw_dir, 'imagesTr')
    labels_dir = os.path.join(args.raw_dir, 'labelsTr')
    os.makedirs(args.out_dir, exist_ok=True)

    # AMOS naming: amos_XXXX.nii.gz
    # CT cases: 0001-0500, MRI cases: 0501-0600
    image_files = sorted([f for f in os.listdir(images_dir) if f.endswith('.nii.gz')])

    ct_count = 0
    for img_file in image_files:
        case_id = img_file.replace('.nii.gz', '')
        case_num = int(case_id.split('_')[-1])

        # Skip MRI cases (501-600)
        if case_num > 500:
            continue

        label_file = img_file
        label_path = os.path.join(labels_dir, label_file)
        image_path = os.path.join(images_dir, img_file)

        if not os.path.exists(label_path):
            print(f"  SKIP {case_id}: no label")
            continue

        # Load
        img_nib = nib.load(image_path)
        lbl_nib = nib.load(label_path)
        image = img_nib.get_fdata()
        label = lbl_nib.get_fdata()
        spacing = img_nib.header.get_zooms()[:3]

        # Preprocess
        image_proc, label_proc = preprocess_ct(
            image, label, spacing, tuple(args.target_spacing)
        )

        # Save
        np.save(os.path.join(args.out_dir, f'{case_id}_image.npy'), image_proc)
        np.save(os.path.join(args.out_dir, f'{case_id}_label.npy'), label_proc)

        ct_count += 1
        if ct_count % 20 == 0:
            print(f"  Processed {ct_count} CT volumes...")

    print(f"\nDone. {ct_count} CT volumes saved to {args.out_dir}")


if __name__ == '__main__':
    main()
