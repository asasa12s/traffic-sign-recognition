
import json
from pathlib import Path

import matplotlib.pyplot as plt


# Project directories
BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "Training Graphs"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# Model names and their history file locations
MODELS = {
    "Custom CNN": ("custom_cnn", "custom.history.json"),
    "DenseNet121": ("densenet121", "densenet121.history.json"),
    "DenseNet201": ("densenet201", "densenet201.history.json"),
    "InceptionV3": ("inceptionv3", "inceptionv3.history.json"),
    "MobileNetV2": ("mobilenetv2", "mobilenetv2.history.json"),
    "ResNet50V2": ("resnet50v2", "resnet50v2.history.json"),
    "VGG16": ("vgg16", "vgg16.history.json"),
    "Xception": ("xception", "xception.history.json"),
}


def load_history(file_path):
    """Load training history from JSON."""

    with open(file_path, "r", encoding="utf-8") as file:
        data = json.load(file)

    if "epochs" in data:
        epochs = data["epochs"]

        return {
            "accuracy": [item["accuracy"] for item in epochs],
            "val_accuracy": [item["val_accuracy"] for item in epochs],
            "loss": [item["loss"] for item in epochs],
            "val_loss": [item["val_loss"] for item in epochs],
        }

    return {
        "accuracy": data["accuracy"],
        "val_accuracy": data["val_accuracy"],
        "loss": data["loss"],
        "val_loss": data["val_loss"],
    }


def generate_individual_graph(model_name, history):
    """Generate accuracy and loss panels for one model."""

    epochs = range(1, len(history["accuracy"]) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Accuracy
    axes[0].plot(
        epochs, history["accuracy"],
        label="Training Accuracy", marker="o"
    )
    axes[0].plot(
        epochs, history["val_accuracy"],
        label="Validation Accuracy", marker="o"
    )

    axes[0].set_title("Training and Validation Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].set_ylim(0, 1.05)
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Loss
    axes[1].plot(
        epochs, history["loss"],
        label="Training Loss", marker="o"
    )
    axes[1].plot(
        epochs, history["val_loss"],
        label="Validation Loss", marker="o"
    )

    axes[1].set_title("Training and Validation Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    fig.suptitle(f"{model_name} Training History", fontsize=15)
    fig.tight_layout()

    filename = model_name.lower().replace(" ", "_")
    fig.savefig(
        OUTPUT_DIR / f"{filename}_training_history.png",
        dpi=300,
        bbox_inches="tight"
    )
    plt.close(fig)

    print(f"Generated: {model_name}")


def generate_comparison_graph(histories, metric, title, filename, ylabel):
    """Compare a metric across all eight models."""

    fig, ax = plt.subplots(figsize=(12, 7))

    for model_name, history in histories.items():
        values = history[metric]
        epochs = range(1, len(values) + 1)

        ax.plot(epochs, values, marker="o", label=model_name)

    ax.set_title(title)
    ax.set_xlabel("Epoch")
    ax.set_ylabel(ylabel)

    if "accuracy" in metric:
        ax.set_ylim(0, 1.05)

    ax.legend(ncol=2)
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(
        OUTPUT_DIR / filename,
        dpi=300,
        bbox_inches="tight"
    )
    plt.close(fig)

    print(f"Generated: {filename}")


def main():

    print("Loading model training histories...\n")

    histories = {}

    # Load all eight model histories
    for model_name, (folder, filename) in MODELS.items():

        file_path = MODELS_DIR / folder / filename

        if not file_path.exists():
            raise FileNotFoundError(
                f"History file not found: {file_path}"
            )

        histories[model_name] = load_history(file_path)
        print(f"Loaded: {model_name}")

    print("\nGenerating individual graphs...\n")

    # Eight individual figures
    for model_name, history in histories.items():
        generate_individual_graph(model_name, history)

    print("\nGenerating comparison graphs...\n")

    # Four comparison figures
    generate_comparison_graph(
        histories,
        "accuracy",
        "Training Accuracy Comparison",
        "all_models_training_accuracy.png",
        "Accuracy"
    )

    generate_comparison_graph(
        histories,
        "val_accuracy",
        "Validation Accuracy Comparison",
        "all_models_validation_accuracy.png",
        "Accuracy"
    )

    generate_comparison_graph(
        histories,
        "loss",
        "Training Loss Comparison",
        "all_models_training_loss.png",
        "Loss"
    )

    generate_comparison_graph(
        histories,
        "val_loss",
        "Validation Loss Comparison",
        "all_models_validation_loss.png",
        "Loss"
    )

    print("\n" + "=" * 50)
    print("SUCCESS: All 12 figures generated.")
    print(f"Output folder: {OUTPUT_DIR}")
    print("=" * 50)


if __name__ == "__main__":
    main()
