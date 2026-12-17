
import json
import random
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image

# Project paths
ROOT = Path(__file__).resolve().parent
SPLIT_DIR = ROOT / "dataset" / "splits"

# Load training data
df = pd.read_csv(SPLIT_DIR / "train.csv")

# Load class names
with open(SPLIT_DIR / "class_names.json", encoding="utf-8") as f:
    class_names = json.load(f)

print("=" * 55)
print("       AGROVISION AI - IMAGE VISUALIZATION")
print("=" * 55)

# Display random samples from different classes
random.seed(42)

selected_classes = random.sample(class_names, 12)

fig, axes = plt.subplots(3, 4, figsize=(15, 11))

for ax, class_name in zip(axes.flat, selected_classes):

    class_images = df[df["class_name"] == class_name]

    sample = class_images.sample(
        n=1,
        random_state=42
    ).iloc[0]

    image_path = Path(sample["filepath"])

    try:
        image = Image.open(image_path).convert("RGB")

        ax.imshow(image)
        ax.set_title(
            class_name.replace("___", "\n").replace("_", " "),
            fontsize=8
        )
        ax.axis("off")

    except Exception as e:
        ax.set_title(f"Image error: {e}", fontsize=7)
        ax.axis("off")

plt.suptitle(
    "AgroVision AI - PlantVillage Sample Images",
    fontsize=16
)

plt.tight_layout()

output = ROOT / "dataset" / "sample_images.png"
plt.savefig(output, dpi=150, bbox_inches="tight")

print("\nSample visualization saved:", output)

plt.show()

# Display class distribution
counts = df["class_name"].value_counts().sort_values()

plt.figure(figsize=(12, 10))
counts.plot(kind="barh")

plt.title("Training Dataset - Class Distribution")
plt.xlabel("Number of Images")
plt.ylabel("Plant Disease Classes")
plt.tight_layout()

distribution_output = ROOT / "dataset" / "class_distribution.png"
plt.savefig(distribution_output, dpi=150, bbox_inches="tight")

print("Class distribution saved:", distribution_output)

plt.show()

print("\nImage visualization completed!")
