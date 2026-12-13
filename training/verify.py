import os
from pathlib import Path

import matplotlib.pyplot as plt
from PIL import Image

BASE_DIR = Path(__file__).resolve().parents[1]
DATASET_DIR = BASE_DIR / "dataset"
DOCS_DIR = BASE_DIR / "docs"
DOCS_DIR.mkdir(parents=True, exist_ok=True)

fig, axes = plt.subplots(2, 5, figsize=(15, 6))
fig.suptitle('Verify: Are labels correct?', fontsize=14)

for i, cls in enumerate(['open', 'closed']):
    folder = DATASET_DIR / 'train' / cls
    files  = os.listdir(folder)[:5]
    for j, f in enumerate(files):
        img = Image.open(folder / f)
        axes[i][j].imshow(img, cmap='gray')
        axes[i][j].set_title(f'{cls}',
                             color='green' if cls=='open' else 'red')
        axes[i][j].axis('off')

plt.tight_layout()
plt.savefig(str(DOCS_DIR / 'verify_labels.png'), dpi=100)
print("Open docs/verify_labels.png to check!")