
"""
Train an ImageNet-pretrained InceptionV3 traffic-sign classifier.

Run from the project root:
    python training/train_inceptionv3.py

Output files:
    models/inceptionv3/inceptionv3.keras
    models/inceptionv3/inceptionv3.history.json
"""

from pathlib import Path
import gc
import json
import os
import random

import numpy as np
import pandas as pd
import tensorflow as tf

from tensorflow.keras import Model
from tensorflow.keras.applications import InceptionV3
from tensorflow.keras.applications.inception_v3 import preprocess_input
from tensorflow.keras.callbacks import (
    Callback,
    ModelCheckpoint,
    ReduceLROnPlateau,
)
from tensorflow.keras.layers import (
    Input,
    GlobalAveragePooling2D,
    Dense,
    BatchNormalization,
    Dropout,
)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.regularizers import l2
from tensorflow.keras.preprocessing.image import ImageDataGenerator


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

TRAIN_CSV = PROJECT_ROOT / "dataset" / "splits" / "train_8000.csv"
VALIDATION_CSV = PROJECT_ROOT / "dataset" / "splits" / "validation.csv"

MODEL_DIR = PROJECT_ROOT / "models" / "inceptionv3"
MODEL_PATH = MODEL_DIR / "inceptionv3.keras"
HISTORY_PATH = MODEL_DIR / "inceptionv3.history.json"

IMAGE_SIZE = (299, 299)
NUM_CLASSES = 43
BATCH_SIZE = 64

HEAD_EPOCHS = 8
FINE_TUNE_EPOCHS = 12
TOTAL_EPOCHS = HEAD_EPOCHS + FINE_TUNE_EPOCHS

HEAD_LEARNING_RATE = 0.0005
FINE_TUNE_LEARNING_RATE = 0.00001

L2_STRENGTH = 0.0001
DROPOUT_RATE = 0.5

EXPECTED_TRAIN_IMAGES = 8000
EXPECTED_VALIDATION_IMAGES = 7842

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
# 3. LOAD AND VALIDATE DATASET
# ============================================================

def resolve_image_paths(dataframe, dataset_name):

    """
    Resolve CSV image paths and verify that every image exists.
    Absolute Windows paths in the supplied CSVs are preserved.
    """

    resolved_paths = []

    for raw_path in dataframe["image_path"]:

        if pd.isna(raw_path) or not str(raw_path).strip():
            raise ValueError(
                f"{dataset_name} CSV contains an empty image path."
            )

        image_path = Path(str(raw_path)).expanduser()

        if not image_path.is_absolute():
            image_path = PROJECT_ROOT / image_path

        image_path = image_path.resolve()

        if not image_path.is_file():

            raise FileNotFoundError(
                f"{dataset_name} image does not exist:\n{image_path}"
            )

        resolved_paths.append(str(image_path))

    dataframe = dataframe.copy()
    dataframe["image_path"] = resolved_paths

    if dataframe["image_path"].duplicated().any():

        duplicate = dataframe.loc[
            dataframe["image_path"].duplicated(),
            "image_path"
        ].iloc[0]

        raise ValueError(
            f"{dataset_name} CSV contains duplicate image paths:\n"
            f"{duplicate}"
        )

    return dataframe


def load_and_validate_dataframes():

    if not TRAIN_CSV.is_file():
        raise FileNotFoundError(
            f"Training CSV not found: {TRAIN_CSV}"
        )

    if not VALIDATION_CSV.is_file():
        raise FileNotFoundError(
            f"Validation CSV not found: {VALIDATION_CSV}"
        )

    train_df = pd.read_csv(TRAIN_CSV)
    validation_df = pd.read_csv(VALIDATION_CSV)

    required_columns = {"image_path", "class_id"}

    for name, dataframe in (
        ("Training", train_df),
        ("Validation", validation_df)
    ):

        missing = required_columns - set(dataframe.columns)

        if missing:
            raise ValueError(
                f"{name} CSV is missing columns: {sorted(missing)}"
            )

        dataframe["class_id"] = dataframe["class_id"].astype(str)

        invalid = set(dataframe["class_id"]) - set(CLASS_IDS)

        if invalid:
            raise ValueError(
                f"{name} CSV contains invalid class IDs: "
                f"{sorted(invalid)}"
            )

        present = set(dataframe["class_id"].unique())

        if present != set(CLASS_IDS):

            missing_classes = set(CLASS_IDS) - present

            raise ValueError(
                f"{name} CSV does not contain all 43 classes. "
                f"Missing IDs: {sorted(missing_classes)}"
            )

    if len(train_df) != EXPECTED_TRAIN_IMAGES:

        raise ValueError(
            f"Expected {EXPECTED_TRAIN_IMAGES:,} training rows; "
            f"found {len(train_df):,}."
        )

    if len(validation_df) != EXPECTED_VALIDATION_IMAGES:

        raise ValueError(
            f"Expected {EXPECTED_VALIDATION_IMAGES:,} validation rows; "
            f"found {len(validation_df):,}."
        )

    train_df = resolve_image_paths(train_df, "Training")
    validation_df = resolve_image_paths(
        validation_df,
        "Validation"
    )

    # Check for train-validation path overlap.
    overlap = set(train_df["image_path"]).intersection(
        validation_df["image_path"]
    )

    if overlap:

        raise ValueError(
            "Data leakage check failed: training and validation "
            "contain shared image paths.\n"
            f"Example: {next(iter(overlap))}"
        )

    print("\nDATASET VALIDATION PASSED")
    print("-" * 50)
    print(f"Training images:   {len(train_df):,}")
    print(f"Validation images: {len(validation_df):,}")
    print(f"Classes:           {NUM_CLASSES}")
    print(f"Input size:        {IMAGE_SIZE[0]} x {IMAGE_SIZE[1]}")
    print(f"Batch size:        {BATCH_SIZE}")

    return train_df, validation_df


# ============================================================
# 4. CLASS WEIGHTS
# ============================================================

def calculate_class_weights(train_df):

    counts = train_df["class_id"].value_counts()

    weights = {}

    for class_index in range(NUM_CLASSES):

        count = int(counts.get(str(class_index), 0))

        if count == 0:

            raise ValueError(
                f"Class {class_index} has no training samples."
            )

        weights[class_index] = (
            len(train_df) / (NUM_CLASSES * count)
        )

    return weights


# ============================================================
# 5. DATA GENERATORS
# ============================================================

def create_data_generators(train_df, validation_df):

    # InceptionV3 preprocessing scales RGB values to [-1, 1].
    # Augmentation is applied only to training images.
    # Horizontal flipping is intentionally excluded because
    # traffic-sign orientation can affect the class meaning.

    train_datagen = ImageDataGenerator(
        preprocessing_function=preprocess_input,
        rotation_range=10,
        width_shift_range=0.10,
        height_shift_range=0.10,
        zoom_range=0.10,
        shear_range=0.10,
        brightness_range=(0.90, 1.10),
        fill_mode="nearest",
    )

    validation_datagen = ImageDataGenerator(
        preprocessing_function=preprocess_input
    )

    train_generator = train_datagen.flow_from_dataframe(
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
        validate_filenames=True,
        interpolation="bilinear",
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
        validate_filenames=True,
        interpolation="bilinear",
    )

    if train_generator.samples != EXPECTED_TRAIN_IMAGES:

        raise RuntimeError(
            f"Training generator loaded {train_generator.samples}; "
            f"expected {EXPECTED_TRAIN_IMAGES}."
        )

    if validation_generator.samples != EXPECTED_VALIDATION_IMAGES:

        raise RuntimeError(
            f"Validation generator loaded "
            f"{validation_generator.samples}; "
            f"expected {EXPECTED_VALIDATION_IMAGES}."
        )

    print("\nRunning image-batch preflight checks...")

    # Read one batch from each generator to check image decoding,
    # tensor dimensions, labels and preprocessed numerical values.

    x_train, y_train = train_generator[0]
    x_val, y_val = validation_generator[0]

    expected_shape = (
        IMAGE_SIZE[0],
        IMAGE_SIZE[1],
        3
    )

    if (
        x_train.shape[1:] != expected_shape
        or x_val.shape[1:] != expected_shape
    ):

        raise RuntimeError(
            f"Unexpected image tensor shapes: "
            f"train={x_train.shape}, val={x_val.shape}"
        )

    if (
        y_train.shape[1] != NUM_CLASSES
        or y_val.shape[1] != NUM_CLASSES
    ):

        raise RuntimeError(
            f"Unexpected label tensor shapes: "
            f"train={y_train.shape}, val={y_val.shape}"
        )

    if (
        not np.isfinite(x_train).all()
        or not np.isfinite(x_val).all()
    ):

        raise RuntimeError(
            "A preflight image batch contains NaN or infinite values."
        )

    del x_train, y_train, x_val, y_val

    train_generator.reset()
    validation_generator.reset()

    print("Image-batch preflight checks passed.")

    print(f"Training batches:   {len(train_generator)}")
    print(f"Validation batches: {len(validation_generator)}")

    return train_generator, validation_generator


# ============================================================
# 6. BUILD INCEPTIONV3 MODEL
# ============================================================

def build_inceptionv3_model():

    inputs = Input(
        shape=(*IMAGE_SIZE, 3),
        name="input_image"
    )

    backbone = InceptionV3(
        include_top=False,
        weights="imagenet",
        input_shape=(*IMAGE_SIZE, 3),
    )

    # Freeze pretrained feature extractor for stage 1.
    backbone.trainable = False

    # Keep pretrained BatchNormalization layers in inference mode.
    features = backbone(inputs, training=False)

    x = GlobalAveragePooling2D(
        name="global_average_pooling"
    )(features)

    x = Dense(
        512,
        activation="relu",
        kernel_regularizer=l2(L2_STRENGTH),
        name="classifier_dense",
    )(x)

    x = BatchNormalization(
        name="classifier_batch_normalization"
    )(x)

    x = Dropout(
        DROPOUT_RATE,
        name="classifier_dropout"
    )(x)

    outputs = Dense(
        NUM_CLASSES,
        activation="softmax",
        name="predictions"
    )(x)

    model = Model(
        inputs=inputs,
        outputs=outputs,
        name="InceptionV3_Traffic_Sign_Classifier",
    )

    return model, backbone


def compile_model(model, learning_rate):

    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )


# ============================================================
# 7. SAVE HISTORY AFTER EVERY EPOCH
# ============================================================

class TrainingHistorySaver(Callback):

    def __init__(self):

        super().__init__()
        self.records = []

    def on_epoch_end(self, epoch, logs=None):

        logs = logs or {}

        required = (
            "accuracy",
            "val_accuracy",
            "loss",
            "val_loss"
        )

        missing = [
            key for key in required
            if key not in logs
        ]

        if missing:

            raise RuntimeError(
                f"History metrics missing at epoch end: {missing}"
            )

        # This callback runs before ReduceLROnPlateau.
        # Therefore, this records the learning rate used during
        # the epoch that has just completed.

        learning_rate = float(
            tf.keras.backend.get_value(
                self.model.optimizer.learning_rate
            )
        )

        record = {
            "epoch": int(epoch + 1),
            "stage": (
                "head_training"
                if epoch < HEAD_EPOCHS
                else "fine_tuning"
            ),
            "accuracy": float(logs["accuracy"]),
            "val_accuracy": float(logs["val_accuracy"]),
            "loss": float(logs["loss"]),
            "val_loss": float(logs["val_loss"]),
            "learning_rate": learning_rate,
        }

        self.records.append(record)

        history_data = {
            "model": "InceptionV3",
            "training_images": EXPECTED_TRAIN_IMAGES,
            "validation_images": EXPECTED_VALIDATION_IMAGES,
            "num_classes": NUM_CLASSES,
            "image_size": list(IMAGE_SIZE),
            "batch_size": BATCH_SIZE,
            "head_epochs": HEAD_EPOCHS,
            "fine_tune_epochs": FINE_TUNE_EPOCHS,
            "planned_epochs": TOTAL_EPOCHS,
            "epochs_recorded": len(self.records),
            "epochs": self.records,
        }

        # Atomic JSON update protects the last completed epoch's history.
        temporary_path = HISTORY_PATH.with_name(
            HISTORY_PATH.name + ".tmp"
        )

        with open(
            temporary_path,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                history_data,
                file,
                indent=4
            )

            file.flush()
            os.fsync(file.fileno())

        os.replace(
            temporary_path,
            HISTORY_PATH
        )

        print(
            f"\nTraining history saved: "
            f"{len(self.records)}/{TOTAL_EPOCHS} epochs."
        )


def create_lr_scheduler():

    return ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=2,
        min_lr=1e-7,
        verbose=1,
    )


# ============================================================
# 8. FINE-TUNING STRATEGY
# ============================================================

def unfreeze_final_inception_module(backbone):

    """
    Fine-tune later InceptionV3 layers after mixed9.
    Keep all BatchNormalization layers frozen.
    """

    mixed9_index = next(
        (
            i
            for i, layer in enumerate(backbone.layers)
            if layer.name == "mixed9"
        ),
        None,
    )

    if mixed9_index is None:

        raise RuntimeError(
            "Could not find InceptionV3 layer 'mixed9'."
        )

    fine_tune_start = mixed9_index + 1

    backbone.trainable = True

    for index, layer in enumerate(backbone.layers):

        if isinstance(layer, BatchNormalization):

            layer.trainable = False

        else:

            layer.trainable = index >= fine_tune_start

    trainable_layers = [
        layer.name
        for layer in backbone.layers
        if layer.trainable
    ]

    if not trainable_layers:

        raise RuntimeError(
            "No InceptionV3 backbone layers were enabled for fine-tuning."
        )

    print(
        f"Trainable InceptionV3 backbone layers: "
        f"{len(trainable_layers)}"
    )

    print(
        "Backbone BatchNormalization layers remain frozen."
    )

    return trainable_layers


# ============================================================
# 9. MAIN TRAINING PIPELINE
# ============================================================

def train_inceptionv3():

    print("=" * 70)
    print("INCEPTIONV3 TRAFFIC SIGN RECOGNITION")
    print("TWO-STAGE TRANSFER LEARNING")
    print("=" * 70)

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Protect existing model and history files from accidental overwrite.
    if MODEL_PATH.exists() or HISTORY_PATH.exists():

        raise FileExistsError(
            "An InceptionV3 output already exists. "
            "This script will not overwrite previous results:\n"
            f"  {MODEL_PATH}\n"
            f"  {HISTORY_PATH}\n"
            "Move or rename existing output files before a new run."
        )

    # Load and validate CSV files.
    train_df, validation_df = load_and_validate_dataframes()

    # Calculate class weights using training data only.
    class_weights = calculate_class_weights(train_df)

    print("\nClass weights calculated from training data only.")

    # Create training and validation generators.
    train_generator, validation_generator = create_data_generators(
        train_df,
        validation_df
    )

    # Build model.
    print("\nBuilding InceptionV3 model...")

    model, backbone = build_inceptionv3_model()

    model.summary()

    # Create callbacks once and reuse the same best-checkpoint
    # and history-saving callbacks across both training stages.
    history_saver = TrainingHistorySaver()

    checkpoint = ModelCheckpoint(
        filepath=str(MODEL_PATH),
        monitor="val_accuracy",
        mode="max",
        save_best_only=True,
        verbose=1,
    )

    # --------------------------------------------------------
    # STAGE 1: CLASSIFICATION HEAD TRAINING
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("STAGE 1: CLASSIFICATION HEAD TRAINING")
    print("=" * 70)

    compile_model(
        model,
        HEAD_LEARNING_RATE
    )

    stage_one_history = model.fit(
        train_generator,
        validation_data=validation_generator,
        initial_epoch=0,
        epochs=HEAD_EPOCHS,
        class_weight=class_weights,
        callbacks=[
            checkpoint,
            history_saver,
            create_lr_scheduler(),
        ],
        verbose=1,
    )

    if len(stage_one_history.epoch) != HEAD_EPOCHS:

        raise RuntimeError(
            "Stage 1 did not complete all 8 planned epochs."
        )

    # --------------------------------------------------------
    # STAGE 2: FINE-TUNING
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("STAGE 2: FINE-TUNING INCEPTIONV3")
    print("=" * 70)

    trainable_layers = unfreeze_final_inception_module(
        backbone
    )

    print(
        "Fine-tuning layers: "
        + ", ".join(trainable_layers)
    )

    compile_model(
        model,
        FINE_TUNE_LEARNING_RATE
    )

    stage_two_history = model.fit(
        train_generator,
        validation_data=validation_generator,
        initial_epoch=HEAD_EPOCHS,
        epochs=TOTAL_EPOCHS,
        class_weight=class_weights,
        callbacks=[
            checkpoint,
            history_saver,
            create_lr_scheduler(),
        ],
        verbose=1,
    )

    if len(stage_two_history.epoch) != FINE_TUNE_EPOCHS:

        raise RuntimeError(
            "Stage 2 did not complete all 12 planned epochs."
        )

    # --------------------------------------------------------
    # VERIFY SAVED OUTPUTS
    # --------------------------------------------------------

    if len(history_saver.records) != TOTAL_EPOCHS:

        raise RuntimeError(
            f"Expected {TOTAL_EPOCHS} recorded epochs; "
            f"found {len(history_saver.records)}."
        )

    if not MODEL_PATH.is_file():

        raise FileNotFoundError(
            f"Best checkpoint was not created: {MODEL_PATH}"
        )

    with open(
        HISTORY_PATH,
        "r",
        encoding="utf-8"
    ) as file:

        saved_history = json.load(file)

    if saved_history.get("epochs_recorded") != TOTAL_EPOCHS:

        raise RuntimeError(
            "Saved JSON history does not contain all 20 epochs."
        )

    if len(saved_history.get("epochs", [])) != TOTAL_EPOCHS:

        raise RuntimeError(
            "Saved JSON epoch list does not contain all 20 epochs."
        )

    # --------------------------------------------------------
    # LOAD BEST CHECKPOINT AND EVALUATE
    # --------------------------------------------------------

    print(
        "\nReleasing training model references before "
        "loading the best checkpoint..."
    )

    del model
    del backbone

    gc.collect()
    tf.keras.backend.clear_session()

    print(
        "\nLoading best validation-accuracy checkpoint "
        "for final evaluation..."
    )

    best_model = tf.keras.models.load_model(
        MODEL_PATH,
        compile=False
    )

    compile_model(
        best_model,
        FINE_TUNE_LEARNING_RATE
    )

    validation_generator.reset()

    final_loss, final_accuracy = best_model.evaluate(
        validation_generator,
        verbose=1
    )

    best_record = max(
        saved_history["epochs"],
        key=lambda row: row["val_accuracy"]
    )

    # --------------------------------------------------------
    # FINAL REPORT
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("INCEPTIONV3 TRAINING COMPLETED")
    print("=" * 70)

    print(
        f"Epochs completed:                  "
        f"{TOTAL_EPOCHS}/{TOTAL_EPOCHS}"
    )

    print(
        f"Best epoch:                        "
        f"{best_record['epoch']}"
    )

    print(
        f"Best recorded validation accuracy: "
        f"{best_record['val_accuracy'] * 100:.2f}%"
    )

    print(
        f"Reloaded checkpoint accuracy:      "
        f"{final_accuracy * 100:.2f}%"
    )

    print(
        f"Reloaded checkpoint loss:          "
        f"{final_loss:.4f}"
    )

    print("\nOUTPUT FILES")

    print(f"Model:   {MODEL_PATH}")
    print(f"History: {HISTORY_PATH}")

    print("\nBoth output files were saved successfully.")


# ============================================================
# 10. EXECUTION
# ============================================================

if __name__ == "__main__":

    set_reproducibility()
    train_inceptionv3()
