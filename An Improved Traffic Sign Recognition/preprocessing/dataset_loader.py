
from pathlib import Path
import shutil

# --------------------------------------------------
# Project paths
# --------------------------------------------------

# Root folder: An Improved Traffic Sign Recognition
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Original dataset folder (read-only source)
ORIGINAL_DATA = PROJECT_ROOT.parent / "data"

# New dataset folder
NEW_DATA = PROJECT_ROOT / "dataset" / "raw"


# --------------------------------------------------
# Dataset sources
# --------------------------------------------------

SOURCES = {
    "GTSRB": ORIGINAL_DATA / "Train",
    "Google_Images": ORIGINAL_DATA / "google_images",
}


# --------------------------------------------------
# Copy dataset
# --------------------------------------------------

def copy_dataset():

    NEW_DATA.mkdir(parents=True, exist_ok=True)

    for folder_name, source in SOURCES.items():

        destination = NEW_DATA / folder_name

        if not source.exists():
            print(f"\nERROR: Source folder not found:")
            print(source)
            continue

        if destination.exists():
            print(f"\nAlready exists. Skipping: {destination}")
            continue

        print(f"\nCopying {folder_name}...")
        print(f"From: {source}")
        print(f"To:   {destination}")

        shutil.copytree(source, destination)

        print(f"Successfully copied {folder_name}.")

    print("\n--------------------------------")
    print("DATASET COPYING COMPLETED")
    print("--------------------------------")

    # Count class folders and images
    for folder_name in SOURCES:

        folder = NEW_DATA / folder_name

        if not folder.exists():
            continue

        class_folders = [
            item for item in folder.iterdir()
            if item.is_dir()
        ]

        image_extensions = {
            ".jpg", ".jpeg", ".png", ".bmp", ".webp"
        }

        image_count = sum(
            1
            for item in folder.rglob("*")
            if item.is_file()
            and item.suffix.lower() in image_extensions
        )

        print(f"\n{folder_name}:")
        print(f"Class folders: {len(class_folders)}")
        print(f"Image files: {image_count}")

    print("\nOriginal dataset has not been modified.")


# --------------------------------------------------
# Run
# --------------------------------------------------

if __name__ == "__main__":
    copy_dataset()
