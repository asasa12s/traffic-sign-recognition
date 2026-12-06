
from pathlib import Path
import sys
import json

import tensorflow as tf


# ============================================================
# PROJECT PATHS AND IMPORTS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

PREPROCESSING_PATH = PROJECT_ROOT / "preprocessing"

sys.path.insert(0, str(PREPROCESSING_PATH))

from model_builder import build_model
from data_augmentation import (
    load_training_generator,
    load_validation_generator,
)


# ============================================================
# CONFIGURATION
# ============================================================

TRAIN_CSV = (
    PROJECT_ROOT / "dataset" / "splits" / "train.csv"
)

VALIDATION_CSV = (
    PROJECT_ROOT / "dataset" / "splits" / "validation.csv"
)

MODEL_DIR = (
    PROJECT_ROOT / "models" / "custom_cnn"
)

MODEL_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = MODEL_DIR / "custom.keras"
HISTORY_PATH = MODEL_DIR / "custom.history.json"

BATCH_SIZE = 64
EPOCHS = 20
LEARNING_RATE = 0.001
RANDOM_SEED = 42


# ============================================================
# REPRODUCIBILITY
# ============================================================

tf.keras.utils.set_random_seed(RANDOM_SEED)


# ============================================================
# CALLBACKS
# ============================================================

def create_callbacks():

    return [

        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(MODEL_PATH),
            monitor="val_accuracy",
            save_best_only=True,
            mode="max",
            verbose=1
        ),

        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=5,
            restore_best_weights=True,
            verbose=1
        ),

        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=3,
            min_lr=1e-7,
            verbose=1
        )

    ]


# ============================================================
# SAVE TRAINING HISTORY
# ============================================================

def save_history(history):

    history_data = {
        key: [float(value) for value in values]
        for key, values in history.history.items()
    }

    with open(
        HISTORY_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            history_data,
            file,
            indent=4
        )

    print(f"\nTraining history saved: {HISTORY_PATH}")


# ============================================================
# MAIN TRAINING FUNCTION
# ============================================================

def train_custom_cnn():

    print("=" * 65)
    print("IMPROVED CUSTOM CNN TRAINING")
    print("=" * 65)

    # --------------------------------------------------------
    # LOAD FULL TRAINING DATASET
    # --------------------------------------------------------

    print("\nLoading full training dataset...")

    training_data = load_training_generator(
        TRAIN_CSV,
        batch_size=BATCH_SIZE
    )

    # --------------------------------------------------------
    # LOAD VALIDATION DATASET
    # --------------------------------------------------------

    print("\nLoading validation dataset...")

    validation_data = load_validation_generator(
        VALIDATION_CSV,
        batch_size=BATCH_SIZE
    )

    print("\nDataset summary:")
    print(f"Training images: {training_data.samples}")
    print(f"Validation images: {validation_data.samples}")
    print(f"Training batches: {len(training_data)}")
    print(f"Validation batches: {len(validation_data)}")

    # --------------------------------------------------------
    # BUILD MODEL
    # --------------------------------------------------------

    print("\nBuilding Improved Custom CNN...")

    model = build_model("custom_cnn")

    model.summary()

    # --------------------------------------------------------
    # COMPILE MODEL
    # --------------------------------------------------------

    print("\nCompiling model...")

    optimizer = tf.keras.optimizers.Adam(
        learning_rate=LEARNING_RATE
    )

    model.compile(
        optimizer=optimizer,
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )

    # --------------------------------------------------------
    # TRAIN MODEL
    # --------------------------------------------------------

    print("\nStarting training...")
    print("=" * 65)

    history = model.fit(
        training_data,
        validation_data=validation_data,
        epochs=EPOCHS,
        callbacks=create_callbacks(),
        verbose=1
    )

    # --------------------------------------------------------
    # SAVE TRAINING HISTORY
    # --------------------------------------------------------

    save_history(history)

    # --------------------------------------------------------
    # LOAD BEST SAVED MODEL
    # --------------------------------------------------------

    print("\nLoading best saved model...")

    best_model = tf.keras.models.load_model(
        MODEL_PATH
    )

    # --------------------------------------------------------
    # FINAL VALIDATION EVALUATION
    # --------------------------------------------------------

    print("\nEvaluating best saved model...")

    validation_data.reset()

    evaluation_results = best_model.evaluate(
        validation_data,
        verbose=1
    )

    final_loss = float(evaluation_results[0])
    final_accuracy = float(evaluation_results[1])

    # --------------------------------------------------------
    # BEST EPOCH INFORMATION
    # --------------------------------------------------------

    best_epoch = (
        max(
            range(len(history.history["val_accuracy"])),
            key=lambda i: history.history["val_accuracy"][i]
        ) + 1
    )

    best_accuracy = max(
        history.history["val_accuracy"]
    )

    # --------------------------------------------------------
    # DISPLAY RESULTS
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("IMPROVED CUSTOM CNN TRAINING COMPLETED")
    print("=" * 65)

    print(f"Best epoch: {best_epoch}")

    print(
        f"Best validation accuracy: "
        f"{best_accuracy * 100:.2f}%"
    )

    print(
        f"Final validation loss: "
        f"{final_loss:.4f}"
    )

    print(
        f"Final validation accuracy: "
        f"{final_accuracy * 100:.2f}%"
    )

    print("\nSaved files:")
    print(f"Model: {MODEL_PATH}")
    print(f"History: {HISTORY_PATH}")

    print("\n" + "=" * 65)


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    train_custom_cnn()
