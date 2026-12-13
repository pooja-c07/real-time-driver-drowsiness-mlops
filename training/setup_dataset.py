import glob
import os
import random
import shutil
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
# Path to your extracted MRL data folder (inside your project)
MRL_PATH = BASE_DIR / "data"
DATASET_DIR = BASE_DIR / "dataset"

# Create required folders
for split in ['train', 'val']:
    for cls in ['open', 'closed']:
        (DATASET_DIR / split / cls).mkdir(parents=True, exist_ok=True)

# Find all images
all_imgs = glob.glob(str(MRL_PATH / '**' / '*.png'), recursive=True)
all_imgs += glob.glob(str(MRL_PATH / '**' / '*.jpg'), recursive=True)

# MRL naming: _0_ = closed, _1_ = open
open_imgs   = [f for f in all_imgs if '_1_' in os.path.basename(f)]
closed_imgs = [f for f in all_imgs if '_0_' in os.path.basename(f)]

print(f"Found: {len(open_imgs)} open eyes, {len(closed_imgs)} closed eyes")

# Copy 80% to train, 20% to val
def copy_split(files, cls):
    random.shuffle(files)
    split = int(len(files) * 0.8)
    for i, f in enumerate(files):
        folder = 'train' if i < split else 'val'
        shutil.copy(f, str(DATASET_DIR / folder / cls / os.path.basename(f)))
    print(f"  {cls}: {split} train, {len(files)-split} val")

copy_split(open_imgs, 'open')
copy_split(closed_imgs, 'closed')
print("\nDone! Dataset is ready.")