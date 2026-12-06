
from pathlib import Path
import csv
import random
import math

# --------------------------------------------------
# PROJECT CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

RAW_DATA = PROJECT_ROOT / "dataset" / "raw"
SPLITS_DATA = PROJECT_ROOT / "dataset" / "splits"

GTSRB_PATH = RAW_DATA / "GTSRB"
GOOGLE_PATH = RAW_DATA / "Google_Images"

CLASS_IDS = [str(i) for i in range(43)]

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".webp"
}

VALIDATION_RATIO = 0.20
SUBSET_SIZE = 8000
RANDOM_SEED = 42


# --------------------------------------------------
# GET CLASS IMAGES
# --------------------------------------------------

def get_class_images(source_path, class_id):

    class_path = source_path / class_id

    if not class_path.exists():
        raise FileNotFoundError(
            f"Missing class folder: {class_path}"
        )

    return sorted([
        path
        for path in class_path.rglob("*")
        if path.is_file()
        and path.suffix.lower() in IMAGE_EXTENSIONS
    ])


# --------------------------------------------------
# SPLIT GTSRB INTO TRAINING AND VALIDATION
# --------------------------------------------------

def split_gtsrb():

    rng = random.Random(RANDOM_SEED)

    training_records = []
    validation_records = []

    print("\nSplitting GTSRB dataset...")
    print("-" * 50)

    for class_id in CLASS_IDS:

        images = get_class_images(GTSRB_PATH, class_id)

        if len(images) < 2:
            raise ValueError(
                f"Class {class_id} has fewer than 2 images."
            )

        rng.shuffle(images)

        validation_count = max(
            1,
            math.ceil(len(images) * VALIDATION_RATIO)
        )

        validation_images = images[:validation_count]
        training_images = images[validation_count:]

        for image_path in training_images:
            training_records.append({
                "image_path": str(image_path.resolve()),
                "class_id": int(class_id),
                "source": "GTSRB"
            })

        for image_path in validation_images:
            validation_records.append({
                "image_path": str(image_path.resolve()),
                "class_id": int(class_id),
                "source": "GTSRB"
            })

        print(
            f"Class {class_id:>2}: "
            f"{len(training_images)} training, "
            f"{len(validation_images)} validation"
        )

    return training_records, validation_records


# --------------------------------------------------
# ADD ALL GOOGLE IMAGES TO TRAINING
# --------------------------------------------------

def add_google_images(training_records):

    print("\nAdding Google Images to training...")
    print("-" * 50)

    google_records = []

    for class_id in CLASS_IDS:

        images = get_class_images(GOOGLE_PATH, class_id)

        for image_path in images:
            google_records.append({
                "image_path": str(image_path.resolve()),
                "class_id": int(class_id),
                "source": "Google_Images"
            })

        print(f"Class {class_id:>2}: {len(images)} images")

    print(f"\nTotal Google Images: {len(google_records)}")

    return training_records + google_records


# --------------------------------------------------
# CREATE STRATIFIED 8000-IMAGE SUBSET
# --------------------------------------------------

def create_8000_subset(training_records):

    rng = random.Random(RANDOM_SEED)

    google_records = [
        record for record in training_records
        if record["source"] == "Google_Images"
    ]

    gtsrb_records = [
        record for record in training_records
        if record["source"] == "GTSRB"
    ]

    if len(google_records) > SUBSET_SIZE:
        raise ValueError(
            "Google Images exceed the requested subset size."
        )

    required_gtsrb = SUBSET_SIZE - len(google_records)

    if len(gtsrb_records) < required_gtsrb:
        raise ValueError(
            "Not enough GTSRB images to create the requested subset."
        )

    # Include every Google Image.
    selected_records = google_records.copy()

    # Select GTSRB images proportionally across all 43 classes.
    class_groups = {}

    for class_id in range(43):
        class_groups[class_id] = [
            record for record in gtsrb_records
            if record["class_id"] == class_id
        ]

    total_gtsrb = len(gtsrb_records)

    allocations = {}
    remainders = []

    for class_id, records in class_groups.items():

        exact_allocation = (
            required_gtsrb * len(records) / total_gtsrb
        )

        allocation = min(
            len(records),
            math.floor(exact_allocation)
        )

        allocations[class_id] = allocation

        remainders.append((
            exact_allocation - allocation,
            class_id
        ))

    remaining = required_gtsrb - sum(allocations.values())

    # Distribute remaining places by largest fractional remainder.
    remainders.sort(reverse=True)

    for _, class_id in remainders:

        if remaining == 0:
            break

        if allocations[class_id] < len(class_groups[class_id]):
            allocations[class_id] += 1
            remaining -= 1

    if remaining != 0:
        raise ValueError(
            "Unable to distribute the requested GTSRB subset."
        )

    for class_id, records in class_groups.items():

        rng.shuffle(records)

        selected_records.extend(
            records[:allocations[class_id]]
        )

    rng.shuffle(selected_records)

    if len(selected_records) != SUBSET_SIZE:
        raise ValueError(
            f"Expected {SUBSET_SIZE} images, "
            f"got {len(selected_records)}."
        )

    return selected_records


# --------------------------------------------------
# SAVE CSV MANIFESTS
# --------------------------------------------------

def save_manifest(records, filename):

    SPLITS_DATA.mkdir(parents=True, exist_ok=True)

    output_path = SPLITS_DATA / filename

    with open(
        output_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "image_path",
                "class_id",
                "source"
            ]
        )

        writer.writeheader()
        writer.writerows(records)

    print(f"Saved: {output_path}")

    return output_path


# --------------------------------------------------
# DISPLAY DATASET SUMMARY
# --------------------------------------------------

def display_summary(
    training_records,
    subset_records,
    validation_records
):

    def count_source(records, source):

        return sum(
            1 for record in records
            if record["source"] == source
        )

    print("\n" + "=" * 60)
    print("DATASET SPLIT SUMMARY")
    print("=" * 60)

    print("\nFULL TRAINING DATASET")
    print(f"GTSRB: {count_source(training_records, 'GTSRB')}")
    print(f"Google: {count_source(training_records, 'Google_Images')}")
    print(f"Total: {len(training_records)}")

    print("\n8000-IMAGE TRAINING SUBSET")
    print(f"GTSRB: {count_source(subset_records, 'GTSRB')}")
    print(f"Google: {count_source(subset_records, 'Google_Images')}")
    print(f"Total: {len(subset_records)}")

    print("\nVALIDATION DATASET")
    print(f"GTSRB: {len(validation_records)}")

    print("\nCLASS DISTRIBUTION IN 8000-IMAGE SUBSET")

    for class_id in range(43):

        count = sum(
            1 for record in subset_records
            if record["class_id"] == class_id
        )

        print(f"Class {class_id:>2}: {count} images")


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    print("=" * 60)
    print("TRAFFIC SIGN DATASET SPLITTING")
    print("=" * 60)

    if not GTSRB_PATH.exists():
        raise FileNotFoundError(
            f"GTSRB dataset not found: {GTSRB_PATH}"
        )

    if not GOOGLE_PATH.exists():
        raise FileNotFoundError(
            f"Google Images dataset not found: {GOOGLE_PATH}"
        )

    # Split GTSRB.
    gtsrb_training, validation_records = split_gtsrb()

    # Add all Google Images.
    training_records = add_google_images(gtsrb_training)

    # Create subset for seven transfer-learning models.
    subset_records = create_8000_subset(training_records)

    # Shuffle full training records reproducibly.
    random.Random(RANDOM_SEED).shuffle(training_records)

    # Save all three manifests.
    save_manifest(training_records, "train.csv")
    save_manifest(subset_records, "train_8000.csv")
    save_manifest(validation_records, "validation.csv")

    display_summary(
        training_records,
        subset_records,
        validation_records
    )

    print("\n" + "=" * 60)
    print("DATASET SPLITTING COMPLETED")
    print("=" * 60)

    print("\nRaw images have not been modified.")
    print("No image files have been duplicated.")


if __name__ == "__main__":
    main()
