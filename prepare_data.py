"""
Downloads the Kermany2018 dataset via kagglehub and organises it into:

    data/
    ├── train/
    │   ├── normal/
    │   └── cnv/
    └── val/
        ├── normal/
        └── cnv/

Run once before training:
    python prepare_data.py
"""

import os
import shutil
import kagglehub
from tqdm import tqdm

# ── Output directories ────────────────────────────────────────────────────────
TRAIN_NORMAL = "data/train/normal"
TRAIN_CNV    = "data/train/cnv"
VAL_NORMAL   = "data/val/normal"
VAL_CNV      = "data/val/cnv"

# Clear existing data directory to avoid stale / partial states
if os.path.exists("data"):
    shutil.rmtree("data")

for d in [TRAIN_NORMAL, TRAIN_CNV, VAL_NORMAL, VAL_CNV]:
    os.makedirs(d, exist_ok=True)

print(f"Created directories: {TRAIN_NORMAL}, {TRAIN_CNV}, {VAL_NORMAL}, {VAL_CNV}")

# ── Download dataset ──────────────────────────────────────────────────────────
path = kagglehub.dataset_download("paultimothymooney/kermany2018")


def find_data_root(start_path):
    """Walk from start_path until we find a directory containing both 'train' and 'test'."""
    for root, dirs, _ in os.walk(start_path):
        if "train" in dirs and "test" in dirs:
            return root
    return start_path  # fallback


def get_path(parent, target):
    """Case-insensitive sub-directory lookup."""
    if not os.path.exists(parent):
        return None
    for item in os.listdir(parent):
        if item.upper() == target.upper():
            return os.path.join(parent, item)
    return None


def copy_files(src, dst):
    if not os.path.exists(src):
        print(f"Source not found: {src}")
        return
    for f in tqdm(os.listdir(src), desc=f"Copying {os.path.basename(src)}"):
        shutil.copy(os.path.join(src, f), os.path.join(dst, f))


# ── Locate source folders ─────────────────────────────────────────────────────
dataset_root = find_data_root(path)
print(f"Detected dataset root: {dataset_root}")

train_path = os.path.join(dataset_root, "train")
test_path  = os.path.join(dataset_root, "test")

train_normal_src = get_path(train_path, "NORMAL")
train_cnv_src    = get_path(train_path, "CNV")
test_normal_src  = get_path(test_path,  "NORMAL")
test_cnv_src     = get_path(test_path,  "CNV")

# ── Copy files ────────────────────────────────────────────────────────────────
if train_normal_src and train_cnv_src:
    print("Copying training data...")
    copy_files(train_normal_src, TRAIN_NORMAL)
    copy_files(train_cnv_src,    TRAIN_CNV)

    print("Copying validation data...")
    if test_normal_src and test_cnv_src:
        copy_files(test_normal_src, VAL_NORMAL)
        copy_files(test_cnv_src,    VAL_CNV)
    else:
        print("Warning: validation source folders not found.")
else:
    print(f"Error: NORMAL/CNV folders not found in {train_path}")
    if os.path.exists(train_path):
        print(f"Available: {os.listdir(train_path)}")

print("Data preparation complete.")
