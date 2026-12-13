import glob
import os
import random
import shutil
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
# Path to your MRL data folder
MRL_PATH = BASE_DIR / "data"
DATASET_DIR = BASE_DIR / "dataset"

# Create folders
for split in ['train', 'val']:
    for cls in ['open', 'closed']:
        (DATASET_DIR / split / cls).mkdir(parents=True, exist_ok=True)

# Find all images
all_imgs = glob.glob(str(MRL_PATH / '**' / '*.png'), recursive=True)
all_imgs += glob.glob(str(MRL_PATH / '**' / '*.jpg'), recursive=True)

print(f"Total images found: {len(all_imgs)}")

# Check a few filenames so we can verify
print("\nSample filenames:")
for f in all_imgs[:5]:
    print(" ", os.path.basename(f))

open_imgs   = []
closed_imgs = []

for f in all_imgs:
    name = os.path.basename(f)
    parts = name.split('_')
    
    try:
        # MRL format: s0001_00001_0_0_1_0_1_01.png
        # Index 4 = eye state (0=closed, 1=open)
        eye_state = int(parts[4])
        if eye_state == 1:
            open_imgs.append(f)
        elif eye_state == 0:
            closed_imgs.append(f)
    except (IndexError, ValueError):
        continue

print(f"\nAfter correct labeling:")
print(f"  Open   : {len(open_imgs)}")
print(f"  Closed : {len(closed_imgs)}")

# Balance the classes
min_count = min(len(open_imgs), len(closed_imgs))
open_imgs   = random.sample(open_imgs,   min_count)
closed_imgs = random.sample(closed_imgs, min_count)
print(f"\nBalanced to: {min_count} each")

# Copy 80% train, 20% val
def copy_split(files, cls):
    random.shuffle(files)
    split = int(len(files) * 0.8)
    train_files = files[:split]
    val_files   = files[split:]
    
    for f in train_files:
        shutil.copy(f, str(DATASET_DIR / 'train' / cls / os.path.basename(f)))
    for f in val_files:
        shutil.copy(f, str(DATASET_DIR / 'val' / cls / os.path.basename(f)))
    
    print(f"  {cls}: {len(train_files)} train, {len(val_files)} val")

print("\nCopying files...")
copy_split(open_imgs,   'open')
copy_split(closed_imgs, 'closed')
print("\nDone! Dataset fixed and balanced.")