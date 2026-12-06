
"""
MobileNetV2 Traffic Sign Recognition
ImageNet Transfer Learning with Two-Stage Training

Run from project root:
    python training/train_mobilenetv2.py

Output files:
    models/mobilenetv2/mobilenetv2.keras
    models/mobilenetv2/mobilenetv2.history.json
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
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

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

TRAIN_CSV = (
    PROJECT_ROOT
    / "dataset"
    / "splits"
    / "train_8000.csv"
)

VALIDATION_CSV = (
    PROJECT_ROOT
    / "dataset"
    / "splits"
    / "validation.csv"
)

MODEL_DIR = PROJECT_ROOT / "models" / "mobilenetv2"

MODEL_PATH = MODEL_DIR / "mobilenetv2.keras"

HISTORY_PATH = (
    MODEL_DIR / "mobilenetv2.history.json"
)

IMAGE_SIZE = (224, 224)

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
                f"{dataset_name} image does not exist:\n"
                f"{image_path}"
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
            f"{dataset_name} contains duplicate image paths:\n"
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

    required_columns = {
        "image_path",
        "class_id"
    }

    for name, dataframe in (
        ("Training", train_df),
        ("Validation", validation_df)
    ):

        missing = required_columns - set(dataframe.columns)

        if missing:

            raise ValueError(
                f"{name} CSV is missing columns: {sorted(missing)}"
            )

        dataframe["class_id"] = (
            dataframe["class_id"].astype(str)
        )

        invalid_classes = (
            set(dataframe["class_id"]) - set(CLASS_IDS)
        )

        if invalid_classes:

            raise ValueError(
                f"{name} CSV contains invalid classes: "
                f"{sorted(invalid_classes)}"
            )

        present_classes = set(
            dataframe["class_id"].unique()
        )

        if present_classes != set(CLASS_IDS):

            missing_classes = (
                set(CLASS_IDS) - present_classes
            )

            raise ValueError(
                f"{name} CSV is missing classes: "
                f"{sorted(missing_classes)}"
            )

    if len(train_df) != EXPECTED_TRAIN_IMAGES:

        raise ValueError(
            f"Expected {EXPECTED_TRAIN_IMAGES} training images, "
            f"found {len(train_df)}."
        )

    if len(validation_df) != EXPECTED_VALIDATION_IMAGES:

        raise ValueError(
            f"Expected {EXPECTED_VALIDATION_IMAGES} validation images, "
            f"found {len(validation_df)}."
        )

    train_df = resolve_image_paths(
        train_df,
        "Training"
    )

    validation_df = resolve_image_paths(
        validation_df,
        "Validation"
    )

    overlap = set(
        train_df["image_path"]
    ).intersection(
        validation_df["image_path"]
    )

    if overlap:

        raise ValueError(
            "Data leakage detected: training and validation "
            "share image paths.\n"
            f"Example: {next(iter(overlap))}"
        )

    print("\nDATASET VALIDATION PASSED")
    print("-" * 50)

    print(f"Training images:   {len(train_df):,}")

    print(f"Validation images: {len(validation_df):,}")

    print(f"Classes:           {NUM_CLASSES}")

    print(
        f"Input size:        "
        f"{IMAGE_SIZE[0]} x {IMAGE_SIZE[1]}"
    )

    print(f"Batch size:        {BATCH_SIZE}")

    return train_df, validation_df


# ============================================================
# 4. CLASS WEIGHTS
# ============================================================

def calculate_class_weights(train_df):

    counts = train_df["class_id"].value_counts()

    class_weights = {}

    for class_index in range(NUM_CLASSES):

        count = int(
            counts.get(str(class_index), 0)
        )

        if count == 0:

            raise ValueError(
                f"Class {class_index} has no training images."
            )

        class_weights[class_index] = (
            len(train_df) / (NUM_CLASSES * count)
        )

    return class_weights


# ============================================================
# 5. DATA GENERATORS
# ============================================================

def create_data_generators(
    train_df,
    validation_df
):

    # MobileNetV2 preprocessing converts pixel values to [-1, 1].
    #
    # Augmentation is used only for training.
    # Horizontal flipping is intentionally excluded because
    # traffic-sign orientation can change class meaning.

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
            "Incorrect number of training images loaded."
        )

    if (
        validation_generator.samples
        != EXPECTED_VALIDATION_IMAGES
    ):

        raise RuntimeError(
            "Incorrect number of validation images loaded."
        )

    # --------------------------------------------------------
    # PREFLIGHT IMAGE BATCH CHECK
    # --------------------------------------------------------

    print("\nRunning image-batch preflight checks...")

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
            "Unexpected image tensor dimensions."
        )

    if (
        y_train.shape[1] != NUM_CLASSES
        or y_val.shape[1] != NUM_CLASSES
    ):

        raise RuntimeError(
            "Unexpected label tensor dimensions."
        )

    if (
        not np.isfinite(x_train).all()
        or not np.isfinite(x_val).all()
    ):

        raise RuntimeError(
            "Image batch contains NaN or infinite values."
        )

    del x_train, y_train, x_val, y_val

    train_generator.reset()

    validation_generator.reset()

    print("Image-batch preflight checks passed.")

    print(
        f"Training batches:   {len(train_generator)}"
    )

    print(
        f"Validation batches: {len(validation_generator)}"
    )

    return train_generator, validation_generator


# ============================================================
# 6. BUILD MOBILENETV2 MODEL
# ============================================================

def build_mobilenetv2_model():

    inputs = Input(
        shape=(*IMAGE_SIZE, 3),
        name="input_image"
    )

    backbone = MobileNetV2(
        include_top=False,
        weights="imagenet",
        input_shape=(*IMAGE_SIZE, 3),
    )

    # Stage 1: freeze the pretrained feature extractor.
    backbone.trainable = False

    # Keep pretrained BatchNormalization in inference mode.
    features = backbone(
        inputs,
        training=False
    )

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
        name="MobileNetV2_Traffic_Sign_Classifier",
    )

    return model, backbone


def compile_model(model, learning_rate):

    model.compile(
        optimizer=Adam(
            learning_rate=learning_rate
        ),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )


# ============================================================
# 7. TRAINING HISTORY SAVER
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
            "val_loss",
        ]

        missing = [
            metric
            for metric in required_metrics
            if metric not in logs
        ]

        if missing:

            raise RuntimeError(
                f"Missing history metrics: {missing}"
            )

        # Record the learning rate used during the completed epoch.
        # This callback runs before ReduceLROnPlateau.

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
            "model": "MobileNetV2",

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
# 8. MOBILENETV2 FINE-TUNING STRATEGY
# ============================================================

def unfreeze_final_mobilenet_blocks(backbone):

    """
    Fine-tune the later MobileNetV2 inverted residual blocks.

    Layers from block_13_expand onward are enabled.
    Earlier feature extraction layers remain frozen.
    All BatchNormalization layers remain frozen.
    """

    fine_tune_start_name = "block_13_expand"

    layer_names = [
        layer.name
        for layer in backbone.layers
    ]

    if fine_tune_start_name not in layer_names:

        raise RuntimeError(
            f"Could not find MobileNetV2 layer "
            f"'{fine_tune_start_name}'."
        )

    fine_tune_start = layer_names.index(
        fine_tune_start_name
    )

    backbone.trainable = True

    for index, layer in enumerate(backbone.layers):

        if isinstance(layer, BatchNormalization):

            layer.trainable = False

        else:

            layer.trainable = (
                index >= fine_tune_start
            )

    trainable_layers = [
        layer.name
        for layer in backbone.layers
        if layer.trainable
    ]

    if not trainable_layers:

        raise RuntimeError(
            "No MobileNetV2 layers were enabled for fine-tuning."
        )

    print(
        f"Fine-tuning starts at: {fine_tune_start_name}"
    )

    print(
        f"Trainable backbone layers: {len(trainable_layers)}"
    )

    print(
        "Backbone BatchNormalization layers remain frozen."
    )

    return trainable_layers


# ============================================================
# 9. MAIN TRAINING PIPELINE
# ============================================================

def train_mobilenetv2():

    print("=" * 70)

    print("MOBILENETV2 TRAFFIC SIGN RECOGNITION")

    print("TWO-STAGE TRANSFER LEARNING")

    print("=" * 70)

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Prevent accidental overwriting of previous results.

    if MODEL_PATH.exists() or HISTORY_PATH.exists():

        raise FileExistsError(
            "A MobileNetV2 model or history file already exists.\n"
            "This script will not overwrite previous results.\n\n"
            f"Model: {MODEL_PATH}\n"
            f"History: {HISTORY_PATH}\n\n"
            "Move or rename the existing output files before "
            "starting a new training run."
        )

    # --------------------------------------------------------
    # LOAD DATA
    # --------------------------------------------------------

    train_df, validation_df = (
        load_and_validate_dataframes()
    )

    class_weights = calculate_class_weights(
        train_df
    )

    print(
        "\nClass weights calculated from training data only."
    )

    # --------------------------------------------------------
    # CREATE GENERATORS
    # --------------------------------------------------------

    train_generator, validation_generator = (
        create_data_generators(
            train_df,
            validation_df
        )
    )

    # --------------------------------------------------------
    # BUILD MODEL
    # --------------------------------------------------------

    print("\nBuilding MobileNetV2 model...")

    model, backbone = build_mobilenetv2_model()

    model.summary()

    # Reuse the same checkpoint and history callbacks
    # throughout both training stages.

    history_saver = TrainingHistorySaver()

    checkpoint = ModelCheckpoint(
        filepath=str(MODEL_PATH),
        monitor="val_accuracy",
        mode="max",
        save_best_only=True,
        verbose=1,
    )

    # ========================================================
    # STAGE 1: CLASSIFICATION HEAD TRAINING
    # ========================================================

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
            "Stage 1 did not complete all 8 epochs."
        )

    # ========================================================
    # STAGE 2: FINE-TUNING
    # ========================================================

    print("\n" + "=" * 70)

    print("STAGE 2: FINE-TUNING MOBILENETV2")

    print("=" * 70)

    trainable_layers = unfreeze_final_mobilenet_blocks(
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
            "Stage 2 did not complete all 12 epochs."
        )

    # ========================================================
    # VERIFY TRAINING OUTPUTS
    # ========================================================

    if len(history_saver.records) != TOTAL_EPOCHS:

        raise RuntimeError(
            f"Expected {TOTAL_EPOCHS} recorded epochs; "
            f"found {len(history_saver.records)}."
        )

    if not MODEL_PATH.is_file():

        raise FileNotFoundError(
            f"Best model checkpoint was not created: {MODEL_PATH}"
        )

    with open(
        HISTORY_PATH,
        "r",
        encoding="utf-8"
    ) as file:

        saved_history = json.load(file)

    if saved_history.get("epochs_recorded") != TOTAL_EPOCHS:

        raise RuntimeError(
            "History JSON does not contain all 20 epochs."
        )

    if len(saved_history.get("epochs", [])) != TOTAL_EPOCHS:

        raise RuntimeError(
            "History JSON epoch list is incomplete."
        )

    # ========================================================
    # LOAD BEST CHECKPOINT AND EVALUATE
    # ========================================================

    print(
        "\nReleasing training model references before "
        "loading the best checkpoint..."
    )

    del model

    del backbone

    gc.collect()

    tf.keras.backend.clear_session()

    print(
        "\nLoading best validation-accuracy checkpoint..."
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
        key=lambda record: record["val_accuracy"]
    )

    # ========================================================
    # FINAL REPORT
    # ========================================================

    print("\n" + "=" * 70)

    print("MOBILENETV2 TRAINING COMPLETED")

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

    print(
        "\nBoth output files were saved successfully."
    )


# ============================================================
# 10. EXECUTION
# ============================================================

if __name__ == "__main__":

    set_reproducibility()

    train_mobilenetv2()
