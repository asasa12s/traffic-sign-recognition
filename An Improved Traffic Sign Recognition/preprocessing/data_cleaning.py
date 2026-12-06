
from pathlib import Path
from PIL import Image, UnidentifiedImageError
import json

# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

RAW_DATA = PROJECT_ROOT / "dataset" / "raw"
PROCESSED_DATA = PROJECT_ROOT / "dataset" / "processed"
METADATA_DATA = PROJECT_ROOT / "dataset" / "metadata"

SOURCES = {
    "GTSRB": RAW_DATA / "GTSRB",
    "Google_Images": RAW_DATA / "Google_Images",
}

EXPECTED_CLASSES = [str(i) for i in range(43)]

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".webp"
}


# --------------------------------------------------
# IMAGE VALIDATION
# --------------------------------------------------

def validate_image(image_path):
    """Check whether an image can be opened and decoded."""

    try:
        with Image.open(image_path) as image:
            image.verify()

        # Reopen to verify that pixel data can be decoded.
        with Image.open(image_path) as image:
            image.load()

            return {
                "valid": True,
                "width": image.width,
                "height": image.height,
                "mode": image.mode,
                "error": None
            }

    except (OSError, ValueError, UnidentifiedImageError) as error:
        return {
            "valid": False,
            "width": None,
            "height": None,
            "mode": None,
            "error": str(error)
        }


# --------------------------------------------------
# CLASS FOLDER INSPECTION
# --------------------------------------------------

def inspect_source(source_name, source_path):

    print(f"\nInspecting {source_name}...")
    print("-" * 50)

    if not source_path.exists():
        print(f"ERROR: Folder not found: {source_path}")
        return None

    class_folders = {
        folder.name: folder
        for folder in source_path.iterdir()
        if folder.is_dir()
    }

    missing_classes = [
        class_id
        for class_id in EXPECTED_CLASSES
        if class_id not in class_folders
    ]

    unexpected_classes = [
        class_id
        for class_id in class_folders
        if class_id not in EXPECTED_CLASSES
    ]

    valid_images = 0
    invalid_images = 0
    total_images = 0
    class_report = {}
    invalid_files = []
    dimensions = {}

    for class_id in EXPECTED_CLASSES:

        class_path = class_folders.get(class_id)

        if class_path is None:
            class_report[class_id] = {
                "total": 0,
                "valid": 0,
                "invalid": 0
            }
            continue

        image_files = [
            file_path
            for file_path in class_path.rglob("*")
            if file_path.is_file()
            and file_path.suffix.lower() in IMAGE_EXTENSIONS
        ]

        class_valid = 0
        class_invalid = 0

        for image_path in image_files:

            total_images += 1

            result = validate_image(image_path)

            if result["valid"]:

                valid_images += 1
                class_valid += 1

                size = (
                    result["width"],
                    result["height"]
                )

                dimensions[str(size)] = (
                    dimensions.get(str(size), 0) + 1
                )

            else:

                invalid_images += 1
                class_invalid += 1

                invalid_files.append({
                    "class": class_id,
                    "file": str(image_path),
                    "error": result["error"]
                })

        class_report[class_id] = {
            "total": len(image_files),
            "valid": class_valid,
            "invalid": class_invalid
        }

    report = {
        "source": source_name,
        "source_path": str(source_path),
        "total_classes": len(class_folders),
        "missing_classes": missing_classes,
        "unexpected_classes": unexpected_classes,
        "total_images": total_images,
        "valid_images": valid_images,
        "invalid_images": invalid_images,
        "class_report": class_report,
        "image_dimensions": dimensions,
        "invalid_files": invalid_files
    }

    print(f"Class folders found: {len(class_folders)}")
    print(f"Missing classes: {missing_classes}")
    print(f"Unexpected folders: {unexpected_classes}")
    print(f"Total images: {total_images}")
    print(f"Valid images: {valid_images}")
    print(f"Invalid images: {invalid_images}")

    return report


# --------------------------------------------------
# SAVE DATASET REPORT
# --------------------------------------------------

def save_report(reports):

    METADATA_DATA.mkdir(parents=True, exist_ok=True)

    report_path = (
        METADATA_DATA / "dataset_quality_report.json"
    )

    with open(report_path, "w", encoding="utf-8") as file:
        json.dump(reports, file, indent=4)

    print("\nReport saved successfully:")
    print(report_path)


# --------------------------------------------------
# MAIN EXECUTION
# --------------------------------------------------

def main():

    print("=" * 55)
    print("TRAFFIC SIGN DATASET QUALITY INSPECTION")
    print("=" * 55)

    reports = {}

    for source_name, source_path in SOURCES.items():

        report = inspect_source(source_name, source_path)

        if report is not None:
            reports[source_name] = report

    if reports:
        save_report(reports)

    print("\n" + "=" * 55)
    print("DATASET INSPECTION COMPLETED")
    print("=" * 55)
    print("Raw images have not been modified or deleted.")


if __name__ == "__main__":
    main()
