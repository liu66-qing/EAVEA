"""
Generate and freeze AMOS CT split for TAVEA experiments.
Run ONCE, commit the output JSON, never regenerate.

Usage:
    python generate_amos_split.py
"""
import json
import numpy as np


def generate_split():
    """
    AMOS22 CT cases: amos_0001 to amos_0500 (public labeled: ~200 cases).
    We assume preprocessed cases are available and generate a stratified split.

    Split:
    - target_dev: 100 CT volumes (HP selection, unsupervised)
    - target_test: 100 CT volumes (final evaluation, locked)
    """
    # Seed MUST be fixed and never changed
    rng = np.random.RandomState(42)

    # AMOS public labeled CT cases (typical range: amos_0001 to amos_0200)
    # Actual available cases will be verified on server
    # For now, generate split assuming 200 CT cases
    all_cases = [f"amos_{i:04d}" for i in range(1, 201)]

    # Shuffle deterministically
    rng.shuffle(all_cases)

    split = {
        "description": "AMOS22 CT split for TAVEA. Generated with seed=42. DO NOT REGENERATE.",
        "generated": "2026-05-17",
        "seed": 42,
        "target_dev": sorted(all_cases[:100]),
        "target_test": sorted(all_cases[100:200]),
        "num_dev": 100,
        "num_test": 100,
        "notes": "CT-only (cases 0001-0500). If fewer than 200 CT cases available, adjust proportionally but keep this file as reference."
    }

    return split


def generate_btcv_split():
    """
    BTCV split (fixed):
    - source_train: cases 1-18 (train source model + energy models)
    - source_val: cases 19-21 (energy HP selection)
    - source_test: cases 22-24 (synthetic corruptions, never used for selection)
    - excluded: cases 25-30 (held out, not used)
    """
    # BTCV case naming from preprocessed data
    all_cases = [f"case{i:04d}" for i in range(1, 31)]
    # Note: case0003 may be missing (image not found during preprocessing)

    split = {
        "description": "BTCV split for TAVEA source training. Fixed, DO NOT CHANGE.",
        "source_train": all_cases[:18],
        "source_val": all_cases[18:21],
        "source_test": all_cases[21:24],
        "held_out": all_cases[24:],
        "num_train": 18,
        "num_val": 3,
        "num_test": 3,
        "notes": "case0003 may be missing. 12 overlapping organs evaluated (portal/splenic vein = background)."
    }

    return split


if __name__ == '__main__':
    amos_split = generate_split()
    btcv_split = generate_btcv_split()

    with open('configs/amos_split.json', 'w') as f:
        json.dump(amos_split, f, indent=2)
    print(f"AMOS split saved: {amos_split['num_dev']} dev + {amos_split['num_test']} test")

    with open('configs/btcv_split.json', 'w') as f:
        json.dump(btcv_split, f, indent=2)
    print(f"BTCV split saved: {btcv_split['num_train']} train + {btcv_split['num_val']} val + {btcv_split['num_test']} test")
