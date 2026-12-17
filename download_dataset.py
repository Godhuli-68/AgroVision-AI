
from pathlib import Path
import tensorflow_datasets as tfds

# Dataset storage location
DATA_DIR = Path("dataset/tfds")
DATA_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 55)
print("       AGROVISION AI - DATASET DOWNLOADER")
print("=" * 55)

try:
    print("\n[1] Initializing PlantVillage dataset...")

    builder = tfds.builder(
        "plant_village",
        data_dir=str(DATA_DIR)
    )

    print("\n[2] Downloading and preparing dataset...")
    print("Please wait. This may take some time.")

    builder.download_and_prepare()

    print("\n[3] Dataset downloaded successfully!")

    info = builder.info

    print("\n" + "=" * 55)
    print("              DATASET INFORMATION")
    print("=" * 55)

    print("Dataset Name:", info.name)
    print("Dataset Version:", info.version)
    print("Total Images:", info.splits["train"].num_examples)

    class_names = info.features["label"].names

    print("Total Classes:", len(class_names))

    print("\n[4] Available Plant Disease Classes:\n")

    for index, class_name in enumerate(class_names, start=1):
        print(f"{index:02d}. {class_name}")

    print("\nDataset Location:", DATA_DIR.resolve())

    print("\n" + "=" * 55)
    print("       DATASET PREPARATION COMPLETED!")
    print("=" * 55)

except Exception as e:
    print("\nDATASET DOWNLOAD FAILED!")
    print("Error:", str(e))
    print("\nCheck your internet connection and try again.")
