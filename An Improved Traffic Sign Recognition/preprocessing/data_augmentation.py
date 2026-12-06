
import pandas as pd
from pathlib import Path
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# --------------------------------------------------
# PROJECT CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

SPLITS_PATH = PROJECT_ROOT / "dataset" / "splits"

FULL_TRAIN_CSV = SPLITS_PATH / "train.csv"
SUBSET_TRAIN_CSV = SPLITS_PATH / "train_8000.csv"
VALIDATION_CSV = SPLITS_PATH / "validation.csv"

IMAGE_SIZE = (30, 30)
BATCH_SIZE = 64
RANDOM_SEED = 42

CLASS_IDS = [str(i) for i in range(43)]


# --------------------------------------------------
# TRAINING AUGMENTATION
# --------------------------------------------------

def create_training_augmentation():

    """
    Create the training augmentation pipeline.

    Rotation: 10 degrees
    Width shift: 10%
    Height shift: 10%
    Zoom: 10%
    Shear: 10%

    Pixel normalization: 1/255
    """

    return ImageDataGenerator(
        rescale=1.0 / 255.0,
        rotation_range=10,
        width_shift_range=0.1,
        height_shift_range=0.1,
        zoom_range=0.1,
        shear_range=0.1,
        fill_mode="nearest"
    )


# --------------------------------------------------
# VALIDATION PREPROCESSING
# --------------------------------------------------

def create_validation_generator():

    """
    Validation images are not augmented.
    Only pixel normalization is applied.
    """

    return ImageDataGenerator(
        rescale=1.0 / 255.0
    )


# --------------------------------------------------
# LOAD TRAINING GENERATOR
# --------------------------------------------------

def load_training_generator(
    csv_path,
    batch_size=BATCH_SIZE
):

    """
    Load training images from the specified CSV
    and apply augmentation dynamically.

    Supports both:
    - train.csv (full dataset)
    - train_8000.csv (8,000-image subset)
    """

    csv_path = Path(csv_path)

    if not csv_path.exists():
        raise FileNotFoundError(
            f"Training CSV not found: {csv_path}"
        )

    dataframe = pd.read_csv(csv_path)

    dataframe["class_id"] = (
        dataframe["class_id"].astype(str)
    )

    generator = create_training_augmentation()

    training_data = generator.flow_from_dataframe(
        dataframe=dataframe,
        x_col="image_path",
        y_col="class_id",
        directory=None,
        classes=CLASS_IDS,
        target_size=IMAGE_SIZE,
        color_mode="rgb",
        class_mode="categorical",
        batch_size=batch_size,
        shuffle=True,
        seed=RANDOM_SEED,
        validate_filenames=True
    )

    return training_data


# --------------------------------------------------
# LOAD VALIDATION GENERATOR
# --------------------------------------------------

def load_validation_generator(
    csv_path,
    batch_size=BATCH_SIZE
):

    """
    Load validation images without augmentation.
    Only normalization is applied.
    """

    csv_path = Path(csv_path)

    if not csv_path.exists():
        raise FileNotFoundError(
            f"Validation CSV not found: {csv_path}"
        )

    dataframe = pd.read_csv(csv_path)

    dataframe["class_id"] = (
        dataframe["class_id"].astype(str)
    )

    generator = create_validation_generator()

    validation_data = generator.flow_from_dataframe(
        dataframe=dataframe,
        x_col="image_path",
        y_col="class_id",
        directory=None,
        classes=CLASS_IDS,
        target_size=IMAGE_SIZE,
        color_mode="rgb",
        class_mode="categorical",
        batch_size=batch_size,
        shuffle=False,
        seed=RANDOM_SEED,
        validate_filenames=True
    )

    return validation_data


# --------------------------------------------------
# MAIN TEST
# --------------------------------------------------

if __name__ == "__main__":

    print("=" * 60)
    print("TRAFFIC SIGN DATA AUGMENTATION TEST")
    print("=" * 60)

    # Test full training dataset.
    print("\n1. Loading full training dataset...")

    full_training_data = load_training_generator(
        FULL_TRAIN_CSV
    )

    # Test 8,000-image training subset.
    print("\n2. Loading 8,000-image training subset...")

    subset_training_data = load_training_generator(
        SUBSET_TRAIN_CSV
    )

    # Load validation dataset.
    print("\n3. Loading validation dataset...")

    validation_data = load_validation_generator(
        VALIDATION_CSV
    )

    print("\n" + "=" * 60)
    print("AUGMENTATION PIPELINE VERIFICATION")
    print("=" * 60)

    print(
        f"\nFull training images: "
        f"{full_training_data.samples}"
    )

    print(
        f"8,000 subset images: "
        f"{subset_training_data.samples}"
    )

    print(
        f"Validation images: "
        f"{validation_data.samples}"
    )

    print(
        f"\nFull training batches: "
        f"{len(full_training_data)}"
    )

    print(
        f"Subset training batches: "
        f"{len(subset_training_data)}"
    )

    print(
        f"Validation batches: "
        f"{len(validation_data)}"
    )

    print("\nTraining images: augmentation enabled")
    print("Validation images: augmentation disabled")

    print("\n" + "=" * 60)
    print("AUGMENTATION PIPELINE TEST COMPLETED")
    print("=" * 60)
