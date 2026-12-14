
import math
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from PIL import Image, ImageOps

from config.settings import MODEL_CONFIGS, NUM_CLASSES
from application.utils.image_utils import load_image, preprocess_image
from config.class_name import CLASS_NAMES


# ============================================================
# PROJECT PATHS AND SETTINGS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

VALIDATION_CSV = (
    BASE_DIR / "dataset" / "splits" / "validation.csv"
)

OUTPUT_DIR = (
    BASE_DIR / "Evaluation Graphs" / "Misclassified Analysis"
)

BATCH_SIZE = 32

# Contact sheet settings
IMAGES_PER_SHEET = 20
GRID_COLUMNS = 4

TILE_WIDTH = 180
TILE_HEIGHT = 180

GRID_GAP = 8
OUTER_MARGIN = 12


# ============================================================
# LOAD VALIDATION DATA
# ============================================================

def load_validation_data():

    if not VALIDATION_CSV.exists():
        raise FileNotFoundError(
            f"Validation CSV not found:\n{VALIDATION_CSV}\n"
            "Place validation.csv in the main project folder."
        )

    df = pd.read_csv(VALIDATION_CSV)

    required_columns = {"image_path", "class_id"}

    if not required_columns.issubset(df.columns):
        raise ValueError(
            "validation.csv must contain image_path "
            "and class_id columns."
        )

    if df.empty:
        raise ValueError("The validation CSV is empty.")

    if not df["class_id"].between(
        0, NUM_CLASSES - 1
    ).all():
        raise ValueError(
            "Invalid class IDs found in validation.csv."
        )

    print(f"Validation images: {len(df)}")

    return df


# ============================================================
# LOAD TRAINED MODEL
# ============================================================

def load_trained_model(model_name):

    model_path = Path(MODEL_CONFIGS[model_name]["path"])

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model file not found:\n{model_path}"
        )

    print(f"\nLoading {model_name}...")

    model = tf.keras.models.load_model(
        model_path,
        compile=False
    )

    if model.output_shape[-1] != NUM_CLASSES:
        raise ValueError(
            f"{model_name} does not have "
            f"{NUM_CLASSES} output classes."
        )

    return model


# ============================================================
# GENERATE PREDICTIONS FOR ONE MODEL
# ============================================================

def predict_with_model(model_name, model, df):

    model_config = MODEL_CONFIGS[model_name]

    true_labels = df["class_id"].to_numpy(dtype=int)
    image_paths = df["image_path"].tolist()

    all_predictions = []
    all_confidences = []

    print(f"Predicting with {model_name}...")

    for start in range(0, len(image_paths), BATCH_SIZE):

        end = min(start + BATCH_SIZE, len(image_paths))

        batch_images = []

        for index in range(start, end):

            image_path = Path(image_paths[index])

            if not image_path.exists():
                raise FileNotFoundError(
                    f"Validation image not found:\n{image_path}\n"
                    f"CSV row: {index + 1}"
                )

            try:

                image = load_image(image_path)

                processed = preprocess_image(
                    image,
                    model_config
                )

                batch_images.append(processed[0])

            except Exception as error:

                raise RuntimeError(
                    f"Could not process image:\n{image_path}\n"
                    f"Reason: {error}"
                ) from error

        batch_array = np.stack(batch_images, axis=0)

        probabilities = model.predict(
            batch_array,
            verbose=0
        )

        if probabilities.shape != (
            len(batch_images),
            NUM_CLASSES
        ):
            raise ValueError(
                f"Unexpected prediction shape from {model_name}: "
                f"{probabilities.shape}"
            )

        predictions = np.argmax(
            probabilities,
            axis=1
        )

        confidences = np.max(
            probabilities,
            axis=1
        )

        all_predictions.extend(predictions.tolist())
        all_confidences.extend(confidences.tolist())

        print(
            f"  Processed {end}/{len(image_paths)} images"
        )

    return {
        "true_labels": true_labels,
        "predicted_labels": np.asarray(
            all_predictions,
            dtype=int
        ),
        "confidences": np.asarray(
            all_confidences,
            dtype=float
        ),
        "image_paths": image_paths
    }


# ============================================================
# SAVE ALL MISCLASSIFIED RECORDS AND IMAGE COPIES
# ============================================================

def save_misclassified_archive(model_name, result):

    model_folder = OUTPUT_DIR / model_name.replace(" ", "_")
    images_folder = model_folder / "images"

    model_folder.mkdir(
        parents=True,
        exist_ok=True
    )

    # Remove old image copies to prevent stale files.
    if images_folder.exists():
        shutil.rmtree(images_folder)

    images_folder.mkdir(
        parents=True,
        exist_ok=True
    )

    true_labels = result["true_labels"]
    predicted_labels = result["predicted_labels"]
    confidences = result["confidences"]
    image_paths = result["image_paths"]

    wrong_indices = np.flatnonzero(
        true_labels != predicted_labels
    )

    records = []

    print(
        f"\nSaving all misclassified images for {model_name}..."
    )

    for index in wrong_indices:

        original_path = Path(image_paths[index])

        actual_id = int(true_labels[index])
        predicted_id = int(predicted_labels[index])

        copied_filename = (
            f"image_{index + 1:05d}_"
            f"actual_{actual_id}_predicted_{predicted_id}"
            f"{original_path.suffix.lower()}"
        )

        copied_path = images_folder / copied_filename

        shutil.copy2(
            original_path,
            copied_path
        )

        records.append({
            "Validation Row": int(index + 1),
            "Original Image Path": str(original_path),
            "Saved Image Path": str(copied_path),
            "Actual Class ID": actual_id,
            "Actual Class Name": CLASS_NAMES[actual_id],
            "Predicted Class ID": predicted_id,
            "Predicted Class Name": CLASS_NAMES[predicted_id],
            "Prediction Confidence (%)": (
                float(confidences[index]) * 100
            )
        })

    columns = [
        "Validation Row",
        "Original Image Path",
        "Saved Image Path",
        "Actual Class ID",
        "Actual Class Name",
        "Predicted Class ID",
        "Predicted Class Name",
        "Prediction Confidence (%)"
    ]

    results_df = pd.DataFrame(
        records,
        columns=columns
    )

    csv_path = model_folder / "misclassified_images.csv"

    results_df.to_csv(
        csv_path,
        index=False,
        float_format="%.4f"
    )

    print(f"Total misclassified images: {len(wrong_indices)}")
    print(f"CSV saved: {csv_path}")
    print(f"Image copies saved in: {images_folder}")

    return wrong_indices, model_folder


# ============================================================
# PREPARE ONE IMAGE TILE
# ============================================================

def prepare_image_tile(image_path):

    with Image.open(image_path) as source_image:

        image = ImageOps.exif_transpose(source_image)
        image = image.convert("RGB")

        # Fill the complete square tile while preserving
        # the original aspect ratio (center crop if necessary).
        tile = ImageOps.fit(
            image,
            (TILE_WIDTH, TILE_HEIGHT),
            method=Image.Resampling.LANCZOS,
            centering=(0.5, 0.5)
        )

    return tile


# ============================================================
# GENERATE COMPACT CONTACT SHEETS IN GROUPS OF 20
# ============================================================

def generate_contact_sheet(
    model_name,
    result,
    wrong_indices,
    model_folder
):

    total_errors = len(wrong_indices)

    # Remove old numbered contact sheets.
    for old_sheet in model_folder.glob("contact_sheet_*.png"):
        old_sheet.unlink()

    # Also remove the old unnumbered contact sheet, if present.
    old_single_sheet = model_folder / "contact_sheet.png"

    if old_single_sheet.exists():
        old_single_sheet.unlink()

    if total_errors == 0:

        print(
            f"No misclassified images for {model_name}."
        )

        return

    total_sheets = math.ceil(
        total_errors / IMAGES_PER_SHEET
    )

    print(
        f"\nGenerating {total_sheets} compact contact sheets "
        f"for {model_name}..."
    )

    for sheet_number in range(total_sheets):

        start = sheet_number * IMAGES_PER_SHEET

        end = min(
            start + IMAGES_PER_SHEET,
            total_errors
        )

        selected_indices = wrong_indices[start:end]

        image_count = len(selected_indices)

        # Use only the rows required for this sheet.
        current_rows = math.ceil(
            image_count / GRID_COLUMNS
        )

        sheet_width = (
            (GRID_COLUMNS * TILE_WIDTH)
            + ((GRID_COLUMNS - 1) * GRID_GAP)
            + (2 * OUTER_MARGIN)
        )

        sheet_height = (
            (current_rows * TILE_HEIGHT)
            + ((current_rows - 1) * GRID_GAP)
            + (2 * OUTER_MARGIN)
        )

        # Compact white background matching the approved preview.
        contact_sheet = Image.new(
            "RGB",
            (sheet_width, sheet_height),
            "white"
        )

        for position, index in enumerate(selected_indices):

            image_path = Path(
                result["image_paths"][index]
            )

            tile = prepare_image_tile(image_path)

            grid_row = position // GRID_COLUMNS
            grid_column = position % GRID_COLUMNS

            x_position = (
                OUTER_MARGIN
                + grid_column * (TILE_WIDTH + GRID_GAP)
            )

            y_position = (
                OUTER_MARGIN
                + grid_row * (TILE_HEIGHT + GRID_GAP)
            )

            contact_sheet.paste(
                tile,
                (x_position, y_position)
            )

        contact_sheet_path = (
            model_folder
            / f"contact_sheet_{sheet_number + 1:03d}.png"
        )

        contact_sheet.save(
            contact_sheet_path,
            format="PNG",
            optimize=True
        )

        print(
            f"Saved {contact_sheet_path.name}: "
            f"{image_count} images "
            f"({GRID_COLUMNS} columns x {current_rows} rows)"
        )

    print(
        f"Generated {total_sheets} contact sheets "
        f"containing all {total_errors} misclassified images."
    )


# ============================================================
# MAIN FUNCTION
# ============================================================

def main():

    print("=" * 65)

    print(
        "COMPLETE MISCLASSIFICATION ANALYSIS "
        "FOR ALL TRAFFIC SIGN MODELS"
    )

    print("=" * 65)

    df = load_validation_data()

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    for model_name in MODEL_CONFIGS:

        model = load_trained_model(model_name)

        try:

            result = predict_with_model(
                model_name,
                model,
                df
            )

            wrong_indices, model_folder = (
                save_misclassified_archive(
                    model_name,
                    result
                )
            )

            generate_contact_sheet(
                model_name,
                result,
                wrong_indices,
                model_folder
            )

        finally:

            del model

            tf.keras.backend.clear_session()

    print("\n" + "=" * 65)

    print("COMPLETE MISCLASSIFICATION ARCHIVE GENERATED")

    print(f"Results saved in: {OUTPUT_DIR}")

    print("=" * 65)


if __name__ == "__main__":
    main()
