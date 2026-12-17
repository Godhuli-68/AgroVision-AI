
from pathlib import Path
import pandas as pd
import json

from sklearn.model_selection import train_test_split

# ==========================================
# AGROVISION AI - DATASET PREPARATION
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parent
DATASET_ROOT = PROJECT_ROOT / "dataset" / "tfds"

OUTPUT_DIR = PROJECT_ROOT / "dataset" / "splits"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}

RANDOM_STATE = 42

print("=" * 60)
print("       AGROVISION AI - DATASET PREPARATION")
print("=" * 60)

# Step 1: Locate extracted dataset
print("\n[1] Locating PlantVillage dataset...")

matches = list(
    DATASET_ROOT.rglob(
        "Plant_leave_diseases_dataset_without_augmentation"
    )
)

if not matches:
    raise FileNotFoundError(
        "PlantVillage extracted directory was not found."
    )

DATASET_PATH = matches[0]

print("Dataset found:", DATASET_PATH)

# Step 2: Read image paths and labels
print("\n[2] Reading image classes...")

records = []

class_folders = sorted(
    folder for folder in DATASET_PATH.iterdir()
    if folder.is_dir()
    and folder.name != "Background_without_leaves"
)

if len(class_folders) != 38:
    raise ValueError(
        f"Expected 38 classes, found {len(class_folders)}"
    )

class_names = [folder.name for folder in class_folders]

for label, folder in enumerate(class_folders):

    images = [
        file for file in folder.iterdir()
        if file.is_file()
        and file.suffix.lower() in IMAGE_EXTENSIONS
    ]

    for image_path in images:
        records.append({
            "filepath": str(image_path.resolve()),
            "label": label,
            "class_name": folder.name
        })

    print(f"{folder.name}: {len(images)} images")

df = pd.DataFrame(records)

if df.empty:
    raise ValueError("No images were found.")

if df["label"].nunique() != 38:
    raise ValueError("Some classes have no images.")

print("\nTotal classes:", df["label"].nunique())
print("Total usable images:", len(df))

# Step 3: Split training and temporary data
print("\n[3] Creating stratified dataset splits...")

train_df, temp_df = train_test_split(
    df,
    test_size=0.30,
    random_state=RANDOM_STATE,
    stratify=df["label"]
)

# Step 4: Split temporary data equally
validation_df, test_df = train_test_split(
    temp_df,
    test_size=0.50,
    random_state=RANDOM_STATE,
    stratify=temp_df["label"]
)

# Step 5: Save CSV files
print("\n[4] Saving dataset manifests...")

train_df.to_csv(
    OUTPUT_DIR / "train.csv",
    index=False
)

validation_df.to_csv(
    OUTPUT_DIR / "validation.csv",
    index=False
)

test_df.to_csv(
    OUTPUT_DIR / "test.csv",
    index=False
)

# Step 6: Save class names
with open(
    OUTPUT_DIR / "class_names.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(class_names, file, indent=4)

# Step 7: Display summary
print("\n" + "=" * 60)
print("             DATASET SPLIT SUMMARY")
print("=" * 60)

print(f"Total images     : {len(df)}")
print(f"Training images  : {len(train_df)}")
print(f"Validation images: {len(validation_df)}")
print(f"Testing images   : {len(test_df)}")
print(f"Total classes    : {len(class_names)}")

print("\nClass distribution verification:")

for class_name in class_names:
    train_count = (train_df["class_name"] == class_name).sum()
    val_count = (validation_df["class_name"] == class_name).sum()
    test_count = (test_df["class_name"] == class_name).sum()

    print(
        f"{class_name}: "
        f"Train={train_count}, "
        f"Validation={val_count}, "
        f"Test={test_count}"
    )

print("\nSaved files:")
print(OUTPUT_DIR / "train.csv")
print(OUTPUT_DIR / "validation.csv")
print(OUTPUT_DIR / "test.csv")
print(OUTPUT_DIR / "class_names.json")

print("\nDATASET PREPARATION COMPLETED!")
print("=" * 60)
