
from pathlib import Path
import os
import gc
import json
import random

import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.utils.class_weight import compute_class_weight

from tensorflow.keras import layers, models, regularizers
from tensorflow.keras.applications import VGG16
from tensorflow.keras.applications.vgg16 import preprocess_input
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import (
    Callback,
    ModelCheckpoint,
    ReduceLROnPlateau
)


# ============================================================
# 1. PROJECT PATHS AND CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

TRAIN_CSV = PROJECT_ROOT / "dataset" / "splits" / "train_8000.csv"
VALIDATION_CSV = PROJECT_ROOT / "dataset" / "splits" / "validation.csv"

MODEL_DIR = PROJECT_ROOT / "models" / "vgg16"

MODEL_PATH = MODEL_DIR / "vgg16.keras"
HISTORY_PATH = MODEL_DIR / "vgg16.history.json"

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 64
NUM_CLASSES = 43

HEAD_EPOCHS = 8
FINE_TUNE_EPOCHS = 12
TOTAL_EPOCHS = HEAD_EPOCHS + FINE_TUNE_EPOCHS

HEAD_LEARNING_RATE = 0.0005
FINE_TUNE_LEARNING_RATE = 0.00001

L2_STRENGTH = 0.0001

RANDOM_SEED = 42

CLASS_IDS = [str(i) for i in range(NUM_CLASSES)]


# ============================================================
# 2. REPRODUCIBILITY
# ============================================================

def set_reproducibility():

    os.environ["PYTHONHASHSEED"] = str(RANDOM_SEED)

    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    tf.keras.utils.set_random_seed(RANDOM_SEED)

    print(f"Random seed: {RANDOM_SEED}")


# ============================================================
# 3. DATASET VALIDATION AND GENERATORS
# ============================================================

def create_data_generators():

    if not TRAIN_CSV.exists():
        raise FileNotFoundError(
            f"Training CSV not found: {TRAIN_CSV}"
        )

    if not VALIDATION_CSV.exists():
        raise FileNotFoundError(
            f"Validation CSV not found: {VALIDATION_CSV}"
        )

    train_df = pd.read_csv(TRAIN_CSV)
    validation_df = pd.read_csv(VALIDATION_CSV)

    required_columns = {"image_path", "class_id"}

    for name, dataframe in [
        ("Training", train_df),
        ("Validation", validation_df)
    ]:

        missing = required_columns - set(dataframe.columns)

        if missing:
            raise ValueError(
                f"{name} CSV is missing columns: {missing}"
            )

        dataframe["class_id"] = (
            dataframe["class_id"].astype(str)
        )

        if not dataframe["class_id"].isin(CLASS_IDS).all():
            raise ValueError(
                f"{name} CSV contains invalid class IDs."
            )

        if dataframe["image_path"].isna().any():
            raise ValueError(
                f"{name} CSV contains empty image paths."
            )

        missing_images = [
            path for path in dataframe["image_path"]
            if not Path(path).is_file()
        ]

        if missing_images:
            raise FileNotFoundError(
                f"{name} dataset contains missing image files. "
                f"First missing file: {missing_images[0]}"
            )

    if len(train_df) != 8000:
        raise ValueError(
            f"Expected 8,000 training images, found {len(train_df)}."
        )

    if len(validation_df) != 7842:
        raise ValueError(
            f"Expected 7,842 validation images, "
            f"found {len(validation_df)}."
        )

    if set(train_df["class_id"]) != set(CLASS_IDS):
        raise ValueError(
            "Training dataset does not contain all 43 classes."
        )

    if set(validation_df["class_id"]) != set(CLASS_IDS):
        raise ValueError(
            "Validation dataset does not contain all 43 classes."
        )

    # --------------------------------------------------------
    # Training augmentation
    # --------------------------------------------------------

    training_datagen = ImageDataGenerator(
        preprocessing_function=preprocess_input,
        rotation_range=10,
        width_shift_range=0.10,
        height_shift_range=0.10,
        zoom_range=0.10,
        shear_range=0.10,
        brightness_range=(0.90, 1.10),
        fill_mode="nearest"
    )

    # Validation images are not augmented.

    validation_datagen = ImageDataGenerator(
        preprocessing_function=preprocess_input
    )

    train_generator = training_datagen.flow_from_dataframe(
        dataframe=train_df,
        x_col="image_path",
        y_col="class_id",
        directory=None,
        classes=CLASS_IDS,
        target_size=IMAGE_SIZE,
        color_mode="rgb",
        class_mode="categorical",
        batch_size=BATCH_SIZE,
        shuffle=True,
        seed=RANDOM_SEED,
        validate_filenames=True
    )

    validation_generator = validation_datagen.flow_from_dataframe(
        dataframe=validation_df,
        x_col="image_path",
        y_col="class_id",
        directory=None,
        classes=CLASS_IDS,
        target_size=IMAGE_SIZE,
        color_mode="rgb",
        class_mode="categorical",
        batch_size=BATCH_SIZE,
        shuffle=False,
        validate_filenames=True
    )

    if train_generator.samples != 8000:
        raise ValueError(
            f"Expected 8,000 loaded training images, "
            f"found {train_generator.samples}."
        )

    if validation_generator.samples != 7842:
        raise ValueError(
            f"Expected 7,842 loaded validation images, "
            f"found {validation_generator.samples}."
        )

    return train_df, train_generator, validation_generator


# ============================================================
# 4. CLASS WEIGHT CALCULATION
# ============================================================

def calculate_class_weights(train_df):

    labels = train_df["class_id"].astype(int).values

    weights = compute_class_weight(
        class_weight="balanced",
        classes=np.arange(NUM_CLASSES),
        y=labels
    )

    class_weights = {
        index: float(weight)
        for index, weight in enumerate(weights)
    }

    print("\nClass weights calculated successfully.")

    return class_weights


# ============================================================
# 5. BUILD VGG16 ARCHITECTURE
# ============================================================

def build_vgg16_model():

    inputs = layers.Input(
        shape=(224, 224, 3),
        name="input_image"
    )

    backbone = VGG16(
        include_top=False,
        weights="imagenet",
        input_shape=(224, 224, 3)
    )

    backbone.trainable = False

    x = backbone(inputs, training=False)

    x = layers.GlobalAveragePooling2D(
        name="global_average_pooling"
    )(x)

    x = layers.Dense(
        512,
        activation="relu",
        kernel_regularizer=regularizers.l2(L2_STRENGTH),
        name="classifier_dense"
    )(x)

    x = layers.BatchNormalization(
        name="classifier_batch_normalization"
    )(x)

    x = layers.Dropout(
        0.5,
        name="classifier_dropout"
    )(x)

    outputs = layers.Dense(
        NUM_CLASSES,
        activation="softmax",
        name="predictions"
    )(x)

    model = models.Model(
        inputs=inputs,
        outputs=outputs,
        name="VGG16_Traffic_Sign_Recognition"
    )

    return model


# ============================================================
# 6. MODEL COMPILATION
# ============================================================

def compile_model(model, learning_rate):

    optimizer = Adam(
        learning_rate=learning_rate
    )

    model.compile(
        optimizer=optimizer,
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model


# ============================================================
# 7. SAVE TRAINING HISTORY AFTER EVERY EPOCH
# ============================================================

class TrainingHistorySaver(Callback):

    def __init__(self):
        super().__init__()
        self.records = []

    def on_epoch_end(self, epoch, logs=None):

        logs = logs or {}

        required_metrics = [
            "accuracy",
            "val_accuracy",
            "loss",
            "val_loss"
        ]

        for metric in required_metrics:
            if metric not in logs:
                raise ValueError(
                    f"Training metric missing: {metric}"
                )

        learning_rate = float(
            tf.keras.backend.get_value(
                self.model.optimizer.learning_rate
            )
        )

        record = {
            "epoch": int(epoch + 1),
            "accuracy": float(logs["accuracy"]),
            "val_accuracy": float(logs["val_accuracy"]),
            "loss": float(logs["loss"]),
            "val_loss": float(logs["val_loss"]),
            "learning_rate": learning_rate
        }

        self.records.append(record)

        history_data = {
            "model": "VGG16",
            "training_images": 8000,
            "validation_images": 7842,
            "planned_epochs": TOTAL_EPOCHS,
            "epochs_recorded": len(self.records),
            "epochs": self.records
        }

        temporary_path = MODEL_DIR / "vgg16.history.tmp"

        with open(
            temporary_path,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(history_data, file, indent=4)
            file.flush()
            os.fsync(file.fileno())

        os.replace(temporary_path, HISTORY_PATH)

        print(
            f"\nTraining history saved: "
            f"{len(self.records)}/{TOTAL_EPOCHS} epochs."
        )


# ============================================================
# 8. TRAINING FUNCTION
# ============================================================

def train_vgg16():

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    # Do not overwrite previous training results.

    if MODEL_PATH.exists() or HISTORY_PATH.exists():
        raise FileExistsError(
            "Previous VGG16 model or history found. "
            "Remove or rename the old files before fresh training."
        )

    print("=" * 70)
    print("VGG16 TRAFFIC SIGN RECOGNITION")
    print("FRESH TWO-STAGE TRANSFER LEARNING")
    print("=" * 70)

    # --------------------------------------------------------
    # Load datasets
    # --------------------------------------------------------

    print("\nLoading datasets...")

    train_df, train_generator, validation_generator = (
        create_data_generators()
    )

    print("\nDataset summary:")
    print(f"Training images: {train_generator.samples}")
    print(f"Validation images: {validation_generator.samples}")
    print(f"Training batches: {len(train_generator)}")
    print(f"Validation batches: {len(validation_generator)}")

    class_weights = calculate_class_weights(train_df)

    # --------------------------------------------------------
    # Build model
    # --------------------------------------------------------

    print("\nBuilding VGG16 model...")

    model = build_vgg16_model()

    model.summary()

    history_saver = TrainingHistorySaver()

    # One checkpoint callback is shared across both stages.
    # Its best validation accuracy is retained throughout training.

    checkpoint = ModelCheckpoint(
        filepath=str(MODEL_PATH),
        monitor="val_accuracy",
        mode="max",
        save_best_only=True,
        verbose=1
    )

    # --------------------------------------------------------
    # STAGE 1: CLASSIFIER HEAD TRAINING
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("STAGE 1: CLASSIFIER HEAD TRAINING")
    print("=" * 70)

    compile_model(model, HEAD_LEARNING_RATE)

    stage1_scheduler = ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=2,
        min_lr=1e-7,
        verbose=1
    )

    model.fit(
        train_generator,
        validation_data=validation_generator,
        initial_epoch=0,
        epochs=HEAD_EPOCHS,
        class_weight=class_weights,
        callbacks=[
            checkpoint,
            history_saver,
            stage1_scheduler
        ],
        verbose=1
    )

    # --------------------------------------------------------
    # STAGE 2: VGG16 FINE-TUNING
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("STAGE 2: VGG16 FINE-TUNING")
    print("=" * 70)

    backbone = model.get_layer("vgg16")

    backbone.trainable = True

    # Unfreeze only the final convolutional block.

    for layer in backbone.layers:
        layer.trainable = layer.name.startswith("block5_conv")

    print("\nTrainable VGG16 layers:")

    for layer in backbone.layers:
        if layer.trainable:
            print(f"  {layer.name}")

    # Recompile after changing trainable layers.

    compile_model(model, FINE_TUNE_LEARNING_RATE)

    stage2_scheduler = ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=2,
        min_lr=1e-7,
        verbose=1
    )

    model.fit(
        train_generator,
        validation_data=validation_generator,
        initial_epoch=HEAD_EPOCHS,
        epochs=TOTAL_EPOCHS,
        class_weight=class_weights,
        callbacks=[
            checkpoint,
            history_saver,
            stage2_scheduler
        ],
        verbose=1
    )

    # --------------------------------------------------------
    # VERIFY TRAINING HISTORY
    # --------------------------------------------------------

    print("\nVerifying training history...")

    with open(
        HISTORY_PATH,
        "r",
        encoding="utf-8"
    ) as file:

        saved_history = json.load(file)

    completed_epochs = saved_history["epochs_recorded"]

    if completed_epochs != len(saved_history["epochs"]):
        raise RuntimeError(
            "Training history verification failed."
        )

    if completed_epochs != TOTAL_EPOCHS:
        raise RuntimeError(
            f"Expected {TOTAL_EPOCHS} completed epochs, "
            f"but found {completed_epochs}."
        )

    print(f"Verified training epochs: {completed_epochs}")

    # --------------------------------------------------------
    # LOAD AND EVALUATE BEST CHECKPOINT
    # --------------------------------------------------------

    if not MODEL_PATH.exists():
        raise RuntimeError(
            "VGG16 model checkpoint was not created."
        )

    print("\nLoading best VGG16 checkpoint...")

    del model
    gc.collect()

    best_model = tf.keras.models.load_model(
        MODEL_PATH,
        compile=False
    )

    compile_model(best_model, FINE_TUNE_LEARNING_RATE)

    validation_generator.reset()

    final_loss, final_accuracy = best_model.evaluate(
        validation_generator,
        verbose=1
    )

    # --------------------------------------------------------
    # FINAL SUMMARY
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("VGG16 TRAINING COMPLETED SUCCESSFULLY")
    print("=" * 70)

    print(f"Completed epochs: {completed_epochs}/{TOTAL_EPOCHS}")

    print(
        f"Best checkpoint validation accuracy: "
        f"{final_accuracy * 100:.2f}%"
    )

    print(
        f"Best checkpoint validation loss: "
        f"{final_loss:.4f}"
    )

    print("\nSaved files:")
    print(f"Model: {MODEL_PATH}")
    print(f"History: {HISTORY_PATH}")

    print("=" * 70)


# ============================================================
# 9. EXECUTION
# ============================================================

if __name__ == "__main__":

    set_reproducibility()

    train_vgg16()
