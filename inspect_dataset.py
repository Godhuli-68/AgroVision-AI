
from pathlib import Path

ROOT = Path("dataset/tfds")

print("=" * 60)
print("       AGROVISION AI - DATASET INSPECTION")
print("=" * 60)

if not ROOT.exists():
    print("Dataset directory does not exist!")
    raise SystemExit

print("\nSearching extracted folders...\n")

image_extensions = {".jpg", ".jpeg", ".png"}

image_count = 0
class_directories = []

for folder in ROOT.rglob("*"):
    if folder.is_dir():
        images = [
            f for f in folder.iterdir()
            if f.is_file() and f.suffix.lower() in image_extensions
        ]

        if images:
            class_directories.append(folder)
            image_count += len(images)

print("Directories containing images:", len(class_directories))
print("Total images found:", image_count)

print("\nFirst 25 image directories:\n")

for folder in class_directories[:25]:
    count = sum(
        1 for f in folder.iterdir()
        if f.is_file() and f.suffix.lower() in image_extensions
    )
    print(f"{folder}  -->  {count} images")

print("\nChecking expected dataset directory...")

expected = ROOT / "downloads" / "extracted"

matches = list(ROOT.rglob(
    "Plant_leave_diseases_dataset_without_augmentation"
))

if matches:
    for folder in matches:
        print("FOUND:", folder)
else:
    print("Expected folder name not found.")

print("\nInspection completed.")
