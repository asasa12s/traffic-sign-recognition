
import csv
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf

from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay
)

from config.settings import MODEL_CONFIGS, NUM_CLASSES
from application.utils.image_utils import load_image, preprocess_image
from config.class_name import CLASS_NAMES


# ============================================================
# PROJECT PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

VALIDATION_CSV = BASE_DIR / "dataset" / "splits" / "validation.csv"
OUTPUT_DIR = BASE_DIR / "Evaluation Graphs"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

BATCH_SIZE = 32

# Number of examples shown in the misclassified image grid
MAX_MISCLASSIFIED_IMAGES = 32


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
            "validation.csv must contain image_path and class_id columns."
        )

    if df.empty:
        raise ValueError("The validation CSV is empty.")

    if not df["class_id"].between(0, NUM_CLASSES - 1).all():
        raise ValueError("Invalid class IDs found in validation.csv.")

    print(f"Validation images: {len(df)}")

    return df


# ============================================================
# LOAD MODEL
# ============================================================

def load_trained_model(model_name):

    model_path = Path(MODEL_CONFIGS[model_name]["path"])

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model file not found:\n{model_path}"
        )

    print(f"Loading {model_name}...")

    model = tf.keras.models.load_model(
        model_path,
        compile=False
    )

    if model.output_shape[-1] != NUM_CLASSES:
        raise ValueError(
            f"{model_name} does not have {NUM_CLASSES} output classes."
        )

    return model


# ============================================================
# GENERATE PREDICTIONS
# ============================================================

def evaluate_model(model_name, model, df):

    model_config = MODEL_CONFIGS[model_name]

    true_labels = df["class_id"].to_numpy(dtype=int)

    all_predictions = []

    image_paths = df["image_path"].tolist()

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

        if probabilities.shape != (len(batch_images), NUM_CLASSES):
            raise ValueError(
                f"Unexpected prediction shape from {model_name}: "
                f"{probabilities.shape}"
            )

        predictions = np.argmax(probabilities, axis=1)

        all_predictions.extend(predictions.tolist())

        print(
            f"  Processed {end}/{len(image_paths)} images"
        )

    predicted_labels = np.array(all_predictions, dtype=int)

    results = {
        "accuracy": accuracy_score(
            true_labels, predicted_labels
        ),
        "precision": precision_score(
            true_labels,
            predicted_labels,
            average="weighted",
            zero_division=0
        ),
        "recall": recall_score(
            true_labels,
            predicted_labels,
            average="weighted",
            zero_division=0
        ),
        "f1_score": f1_score(
            true_labels,
            predicted_labels,
            average="weighted",
            zero_division=0
        )
    }

    print(
        f"{model_name} accuracy: "
        f"{results['accuracy'] * 100:.2f}%"
    )

    return {
        "metrics": results,
        "true_labels": true_labels,
        "predicted_labels": predicted_labels,
        "image_paths": image_paths
    }


# ============================================================
# GENERATE METRIC COMPARISON GRAPHS
# ============================================================

def generate_metric_graph(results, metric, title, filename):

    model_names = list(results.keys())

    values = [
        results[name]["metrics"][metric] * 100
        for name in model_names
    ]

    fig, ax = plt.subplots(figsize=(11, 6))

    bars = ax.bar(
        model_names,
        values
    )

    ax.set_title(title, fontsize=15)
    ax.set_xlabel("Models")
    ax.set_ylabel("Score (%)")
    ax.set_ylim(0, 105)

    ax.bar_label(
        bars,
        fmt="%.2f%%",
        padding=3
    )

    ax.grid(axis="y", alpha=0.3)
    plt.xticks(rotation=30, ha="right")

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"Generated: {filename}")


# ============================================================
# GENERATE CONFUSION MATRICES
# ============================================================

def generate_confusion_matrices(results):

    for model_name, result in results.items():

        cm = confusion_matrix(
            result["true_labels"],
            result["predicted_labels"],
            labels=np.arange(NUM_CLASSES)
        )

        fig, ax = plt.subplots(figsize=(15, 13))

        display = ConfusionMatrixDisplay(
            confusion_matrix=cm,
            display_labels=np.arange(NUM_CLASSES)
        )

        display.plot(
            ax=ax,
            cmap="Blues",
            colorbar=True,
            values_format="d",
            xticks_rotation="vertical"
        )

        ax.set_title(
            f"{model_name} Confusion Matrix",
            fontsize=16
        )

        ax.set_xlabel("Predicted Class")
        ax.set_ylabel("Actual Class")

        fig.tight_layout()

        filename = (
            model_name.lower().replace(" ", "_")
            + "_confusion_matrix.png"
        )

        fig.savefig(
            OUTPUT_DIR / filename,
            dpi=300,
            bbox_inches="tight"
        )

        plt.close(fig)

        print(f"Generated: {filename}")


# ============================================================
# GENERATE MISCLASSIFIED IMAGE GRID
# ============================================================

def generate_misclassified_grid(results):

    examples = []

    # Collect misclassified examples from all models
    for model_name, result in results.items():

        true_labels = result["true_labels"]
        predicted_labels = result["predicted_labels"]

        wrong_indices = np.where(
            true_labels != predicted_labels
        )[0]

        for index in wrong_indices:

            examples.append({
                "model": model_name,
                "image_path": result["image_paths"][index],
                "actual": int(true_labels[index]),
                "predicted": int(predicted_labels[index])
            })

    if not examples:
        print("No misclassified images were found.")
        return

    # Select examples evenly across models
    selected = []

    for model_name in results:

        model_examples = [
            item for item in examples
            if item["model"] == model_name
        ]

        selected.extend(
            model_examples[:4]
        )

    selected = selected[:MAX_MISCLASSIFIED_IMAGES]

    columns = 4
    rows = int(np.ceil(len(selected) / columns))

    fig, axes = plt.subplots(
        rows,
        columns,
        figsize=(16, rows * 4)
    )

    axes = np.array(axes).reshape(-1)

    for ax, item in zip(axes, selected):

        image = Image.open(
            item["image_path"]
        ).convert("RGB")

        ax.imshow(image)
        ax.set_title(
            f"{item['model']}\n"
            f"Actual: {item['actual']} - "
            f"{CLASS_NAMES[item['actual']]}\n"
            f"Predicted: {item['predicted']} - "
            f"{CLASS_NAMES[item['predicted']]}",
            fontsize=8
        )

        ax.axis("off")

    # Hide unused panels
    for ax in axes[len(selected):]:
        ax.axis("off")

    fig.suptitle(
        "Misclassified Traffic Sign Images",
        fontsize=16
    )

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / "misclassified_images.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("Generated: misclassified_images.png")


# ============================================================
# SAVE NUMERICAL RESULTS
# ============================================================

def save_metrics(results):

    rows = []

    for model_name, result in results.items():

        rows.append({
            "Model": model_name,
            "Accuracy (%)": result["metrics"]["accuracy"] * 100,
            "Weighted Precision (%)": result["metrics"]["precision"] * 100,
            "Weighted Recall (%)": result["metrics"]["recall"] * 100,
            "Weighted F1-Score (%)": result["metrics"]["f1_score"] * 100
        })

    df = pd.DataFrame(rows)

    df.to_csv(
        OUTPUT_DIR / "evaluation_metrics.csv",
        index=False,
        float_format="%.4f"
    )

    print("Saved: evaluation_metrics.csv")


# ============================================================
# MAIN FUNCTION
# ============================================================

def main():

    print("=" * 60)
    print("TRAFFIC SIGN MODEL EVALUATION")
    print("=" * 60)

    df = load_validation_data()

    results = {}

    for model_name in MODEL_CONFIGS:

        model = load_trained_model(model_name)

        results[model_name] = evaluate_model(
            model_name,
            model,
            df
        )

        del model
        tf.keras.backend.clear_session()

    print("\nGenerating metric comparison graphs...")

    generate_metric_graph(
        results,
        "accuracy",
        "Model Accuracy Comparison",
        "accuracy_comparison.png"
    )

    generate_metric_graph(
        results,
        "precision",
        "Weighted Precision Comparison",
        "weighted_precision_comparison.png"
    )

    generate_metric_graph(
        results,
        "recall",
        "Weighted Recall Comparison",
        "weighted_recall_comparison.png"
    )

    generate_metric_graph(
        results,
        "f1_score",
        "Weighted F1-Score Comparison",
        "weighted_f1_comparison.png"
    )

    print("\nGenerating confusion matrices...")

    generate_confusion_matrices(results)

    print("\nGenerating misclassified image grid...")

    generate_misclassified_grid(results)

    print("\nSaving numerical evaluation results...")

    save_metrics(results)

    print("\n" + "=" * 60)
    print("EVALUATION COMPLETED SUCCESSFULLY")
    print(f"Results saved in: {OUTPUT_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    main()
