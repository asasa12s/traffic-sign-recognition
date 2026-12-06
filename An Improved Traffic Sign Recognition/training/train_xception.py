
"""
XCEPTION TRAFFIC SIGN RECOGNITION
Two-stage transfer learning and fine-tuning

Dataset:
    dataset/splits/train_8000.csv
    dataset/splits/validation.csv

Outputs:
    models/xception/xception.keras
    models/xception/xception.history.json

Training:
    Stage 1: 8 epochs - frozen Xception backbone
    Stage 2: 12 epochs - selective fine-tuning

Input:
    299 x 299 RGB

Classes:
    43
"""

import os

# Set these before importing TensorFlow.
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import gc
import json
import random
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

from tensorflow.keras import Model
from tensorflow.keras.applications import Xception
from tensorflow.keras.applications.xception import preprocess_input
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
from tensorflow.keras.preprocessing.image import ImageDataGenerator


# ============================================================
# 1. CONFIGURATION
# ============================================================

SEED = 42

NUM_CLASSES = 43
IMAGE_SIZE = (299, 299)
BATCH_SIZE = 64

HEAD_EPOCHS = 8
FINE_TUNE_EPOCHS = 12
TOTAL_EPOCHS = HEAD_EPOCHS + FINE_TUNE_EPOCHS

HEAD_LEARNING_RATE = 0.0005
FINE_TUNE_LEARNING_RATE = 0.00001

MIN_LEARNING_RATE = 1e-7

DROPOUT_RATE = 0.5
L2_REGULARIZATION = 0.0001

# Project directory: parent of the training folder.
PROJECT_DIR = Path(__file__).resolve().parent.parent

TRAIN_CSV = PROJECT_DIR / "dataset" / "splits" / "train_8000.csv"
VALIDATION_CSV = PROJECT_DIR / "dataset" / "splits" / "validation.csv"

OUTPUT_DIR = PROJECT_DIR / "models" / "xception"

MODEL_PATH = OUTPUT_DIR / "xception.keras"
HISTORY_PATH = OUTPUT_DIR / "xception.history.json"

# Xception fine-tuning begins at this deeper convolutional block.
FINE_TUNE_START_LAYER = "block13_sepconv1"


# ============================================================
# 2. REPRODUCIBILITY
# ============================================================

def set_reproducibility():
    """Set random seeds for reproducible experiments."""

    random.seed(SEED)
    np.random.seed(SEED)
    tf.keras.utils.set_random_seed(SEED)

    print(f"Random seed: {SEED}")


# ============================================================
# 3. DATASET VALIDATION
# ============================================================

def load_and_validate_dataframes():
    """Load CSV files and validate paths, labels and data splits."""

    print("\nLoading dataset CSV files...")

    if not TRAIN_CSV.exists():
        raise FileNotFoundError(
            f"Training CSV not found:\n{TRAIN_CSV}"
        )

    if not VALIDATION_CSV.exists():
        raise FileNotFoundError(
            f"Validation CSV not found:\n{VALIDATION_CSV}"
        )

    train_df = pd.read_csv(TRAIN_CSV)
    val_df = pd.read_csv(VALIDATION_CSV)

    required_columns = {"image_path", "class_id"}

    for name, dataframe in [
        ("Training", train_df),
        ("Validation", val_df),
    ]:
        missing_columns = required_columns - set(dataframe.columns)

        if missing_columns:
            raise ValueError(
                f"{name} CSV is missing columns: {missing_columns}"
            )

        if dataframe.empty:
            raise ValueError(f"{name} CSV is empty.")

        if dataframe[list(required_columns)].isnull().any().any():
            raise ValueError(
                f"{name} CSV contains missing paths or labels."
            )

        if dataframe["image_path"].duplicated().any():
            raise ValueError(
                f"{name} CSV contains duplicate image paths."
            )

        dataframe["class_id"] = pd.to_numeric(
            dataframe["class_id"], errors="raise"
        ).astype(int)

        if not dataframe["class_id"].between(
            0, NUM_CLASSES - 1
        ).all():
            raise ValueError(
                f"{name} CSV contains class IDs outside 0-42."
            )

    train_paths = set(train_df["image_path"].astype(str))
    val_paths = set(val_df["image_path"].astype(str))

    overlap = train_paths.intersection(val_paths)

    if overlap:
        raise ValueError(
            f"Data leakage detected: {len(overlap)} "
            "image paths appear in both datasets."
        )

    train_classes = set(train_df["class_id"].unique())
    val_classes = set(val_df["class_id"].unique())

    expected_classes = set(range(NUM_CLASSES))

    if train_classes != expected_classes:
        raise ValueError(
            "Training dataset does not contain all 43 classes."
        )

    if val_classes != expected_classes:
        raise ValueError(
            "Validation dataset does not contain all 43 classes."
        )

    # Use the project paths as stored in the CSV.
    # Resolve relative paths against the project directory.
    def resolve_path(path):
        path = Path(str(path))

        if not path.is_absolute():
            path = PROJECT_DIR / path

        return str(path.resolve())

    train_df["image_path"] = train_df["image_path"].apply(
        resolve_path
    )

    val_df["image_path"] = val_df["image_path"].apply(
        resolve_path
    )

    # Verify that every referenced image exists.
    for name, dataframe in [
        ("Training", train_df),
        ("Validation", val_df),
    ]:
        missing_paths = [
            path for path in dataframe["image_path"]
            if not Path(path).is_file()
        ]

        if missing_paths:
            raise FileNotFoundError(
                f"{name} dataset contains {len(missing_paths)} "
                f"missing image files.\n"
                f"First missing path: {missing_paths[0]}"
            )

    print("\nDATASET VALIDATION PASSED")
    print("-" * 50)
    print(f"Training images:   {len(train_df):,}")
    print(f"Validation images: {len(val_df):,}")
    print(f"Classes:           {NUM_CLASSES}")
    print(f"Input size:        {IMAGE_SIZE[0]} x {IMAGE_SIZE[1]}")
    print(f"Batch size:        {BATCH_SIZE}")

    return train_df, val_df


# ============================================================
# 4. CLASS WEIGHTS
# ============================================================

def calculate_class_weights(train_df):
    """Calculate class weights using training data only."""

    counts = train_df["class_id"].value_counts().to_dict()
    total_samples = len(train_df)

    class_weights = {}

    for class_id in range(NUM_CLASSES):
        class_count = counts.get(class_id, 0)

        if class_count == 0:
            raise ValueError(
                f"Training class {class_id} has no samples."
            )

        class_weights[class_id] = (
            total_samples / (NUM_CLASSES * class_count)
        )

    print("\nClass weights calculated from training data only.")

    return class_weights


# ============================================================
# 5. IMAGE GENERATORS
# ============================================================

def create_data_generators(train_df, val_df):
    """
    Create training and validation generators.

    Xception preprocessing converts RGB values from
    [0, 255] to [-1, 1].

    Augmentation is applied only to training images.
    """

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

    # Explicit class ordering is essential:
    # class 0 must map to output neuron 0, ..., class 42 to 42.
    class_names = [str(i) for i in range(NUM_CLASSES)]

    train_df = train_df.copy()
    val_df = val_df.copy()

    train_df["class_id"] = train_df["class_id"].astype(str)
    val_df["class_id"] = val_df["class_id"].astype(str)

    train_generator = train_datagen.flow_from_dataframe(
        dataframe=train_df,
        x_col="image_path",
        y_col="class_id",

        classes=class_names,
        class_mode="categorical",

        target_size=IMAGE_SIZE,
        color_mode="rgb",

        batch_size=BATCH_SIZE,
        shuffle=True,
        seed=SEED,

        validate_filenames=True,
    )

    validation_generator = validation_datagen.flow_from_dataframe(
        dataframe=val_df,
        x_col="image_path",
        y_col="class_id",

        classes=class_names,
        class_mode="categorical",

        target_size=IMAGE_SIZE,
        color_mode="rgb",

        batch_size=BATCH_SIZE,
        shuffle=False,

        validate_filenames=True,
    )

    if train_generator.class_indices != validation_generator.class_indices:
        raise ValueError(
            "Training and validation class mappings do not match."
        )

    if len(train_generator) == 0 or len(validation_generator) == 0:
        raise ValueError("One or both data generators are empty.")

    return train_generator, validation_generator


# ============================================================
# 6. IMAGE-BATCH PREFLIGHT CHECKS
# ============================================================

def run_preflight_checks(train_generator, val_generator):
    """Load actual batches and check shapes, labels and values."""

    print("\nRunning image-batch preflight checks...")

    for name, generator in [
        ("Training", train_generator),
        ("Validation", val_generator),
    ]:
        images, labels = generator[0]

        if images.shape[1:] != (
            IMAGE_SIZE[0],
            IMAGE_SIZE[1],
            3,
        ):
            raise ValueError(
                f"{name} image shape is incorrect: {images.shape}"
            )

        if labels.shape[1] != NUM_CLASSES:
            raise ValueError(
                f"{name} label shape is incorrect: {labels.shape}"
            )

        if not np.isfinite(images).all():
            raise ValueError(
                f"{name} images contain NaN or infinite values."
            )

        if not np.isfinite(labels).all():
            raise ValueError(
                f"{name} labels contain NaN or infinite values."
            )

        if images.min() < -1.1 or images.max() > 1.1:
            raise ValueError(
                f"{name} preprocessing values are outside "
                "the expected Xception range."
            )

        if not np.allclose(labels.sum(axis=1), 1.0):
            raise ValueError(
                f"{name} labels are not valid one-hot vectors."
            )

    # Restore generator positions after preflight inspection.
    train_generator.reset()
    val_generator.reset()

    print("Image-batch preflight checks passed.")
    print(f"Training batches:   {len(train_generator)}")
    print(f"Validation batches: {len(val_generator)}")


# ============================================================
# 7. MODEL ARCHITECTURE
# ============================================================

def build_xception_model():
    """Build the Xception transfer-learning classifier."""

    backbone = Xception(
        include_top=False,
        weights="imagenet",
        input_shape=(
            IMAGE_SIZE[0],
            IMAGE_SIZE[1],
            3,
        ),
    )

    backbone.trainable = False

    inputs = Input(
        shape=(IMAGE_SIZE[0], IMAGE_SIZE[1], 3),
        name="input_image",
    )

    # Keep the pretrained backbone in inference mode.
    # This also prevents Batch Normalization statistics
    # from being updated during training.
    x = backbone(inputs, training=False)

    x = GlobalAveragePooling2D(
        name="global_average_pooling"
    )(x)

    x = Dense(
        512,
        activation="relu",
        kernel_regularizer=tf.keras.regularizers.l2(
            L2_REGULARIZATION
        ),
        name="classifier_dense",
    )(x)

    x = BatchNormalization(
        name="classifier_batch_normalization"
    )(x)

    x = Dropout(
        DROPOUT_RATE,
        name="classifier_dropout",
    )(x)

    outputs = Dense(
        NUM_CLASSES,
        activation="softmax",
        name="predictions",
    )(x)

    model = Model(
        inputs=inputs,
        outputs=outputs,
        name="Xception_Traffic_Sign_Classifier",
    )

    return model, backbone


# ============================================================
# 8. COMPILATION
# ============================================================

def compile_model(model, learning_rate):
    """Compile the model with Adam and categorical crossentropy."""

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=learning_rate
        ),

        loss="categorical_crossentropy",

        metrics=[
            tf.keras.metrics.CategoricalAccuracy(
                name="accuracy"
            )
        ],
    )


# ============================================================
# 9. SELECTIVE FINE-TUNING
# ============================================================

def configure_fine_tuning(backbone):
    """
    Unfreeze deeper Xception layers from block13_sepconv1.

    All BatchNormalization layers remain frozen.
    """

    backbone.trainable = True

    fine_tuning_started = False
    trainable_layers = []

    # First confirm the requested layer exists.
    layer_names = [layer.name for layer in backbone.layers]

    if FINE_TUNE_START_LAYER not in layer_names:
        raise ValueError(
            f"Fine-tuning layer '{FINE_TUNE_START_LAYER}' "
            "was not found in the Xception backbone."
        )

    for layer in backbone.layers:

        if layer.name == FINE_TUNE_START_LAYER:
            fine_tuning_started = True

        if not fine_tuning_started:
            layer.trainable = False

        elif isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False

        else:
            layer.trainable = True
            trainable_layers.append(layer.name)

    if not trainable_layers:
        raise RuntimeError(
            "No Xception layers were selected for fine-tuning."
        )

    print(f"\nFine-tuning starts at: {FINE_TUNE_START_LAYER}")
    print(f"Trainable backbone layers: {len(trainable_layers)}")
    print("Backbone BatchNormalization layers remain frozen.")

    print("\nFine-tuning layers:")
    print(", ".join(trainable_layers))

    return trainable_layers


# ============================================================
# 10. TRAINING HISTORY CALLBACK
# ============================================================

class TrainingHistorySaver(Callback):
    """Save training history atomically after every epoch."""

    def __init__(self, history_path):
        super().__init__()

        self.history_path = Path(history_path)
        self.history = {
            "epoch": [],
            "stage": [],
            "loss": [],
            "accuracy": [],
            "val_loss": [],
            "val_accuracy": [],
            "learning_rate": [],
        }

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}

        learning_rate = float(
            tf.keras.backend.get_value(
                self.model.optimizer.learning_rate
            )
        )

        self.history["epoch"].append(int(epoch + 1))

        self.history["stage"].append(
            "classification_head"
            if epoch < HEAD_EPOCHS
            else "fine_tuning"
        )

        self.history["loss"].append(
            float(logs.get("loss", 0.0))
        )

        self.history["accuracy"].append(
            float(logs.get("accuracy", 0.0))
        )

        self.history["val_loss"].append(
            float(logs.get("val_loss", 0.0))
        )

        self.history["val_accuracy"].append(
            float(logs.get("val_accuracy", 0.0))
        )

        self.history["learning_rate"].append(learning_rate)

        self.save_history()

        print(
            f"\nTraining history saved: "
            f"{len(self.history['epoch'])}/{TOTAL_EPOCHS} epochs."
        )

    def save_history(self):
        self.history_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        # Write to a temporary file in the same directory,
        # then atomically replace the history file.
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            suffix=".tmp",
            dir=self.history_path.parent,
            delete=False,
        ) as temp_file:

            json.dump(
                self.history,
                temp_file,
                indent=4,
            )

            temp_path = Path(temp_file.name)

        os.replace(temp_path, self.history_path)


# ============================================================
# 11. CALLBACKS
# ============================================================

def create_callbacks(history_saver):
    """Create checkpoint, learning-rate and history callbacks."""

    checkpoint = ModelCheckpoint(
        filepath=str(MODEL_PATH),

        monitor="val_accuracy",
        mode="max",

        save_best_only=True,
        save_weights_only=False,
        verbose=1,
    )

    reduce_lr = ReduceLROnPlateau(
        monitor="val_loss",

        factor=0.5,
        patience=2,

        min_lr=MIN_LEARNING_RATE,
        verbose=1,
    )

    return [
        checkpoint,
        reduce_lr,
        history_saver,
    ]


# ============================================================
# 12. MAIN TRAINING PIPELINE
# ============================================================

def train_xception():

    print("=" * 70)
    print("XCEPTION TRAFFIC SIGN RECOGNITION")
    print("TWO-STAGE TRANSFER LEARNING")
    print("=" * 70)

    set_reproducibility()

    # Prevent accidental overwriting of completed experiments.
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if MODEL_PATH.exists() or HISTORY_PATH.exists():
        raise FileExistsError(
            "\nExisting Xception output detected.\n"
            f"Model:   {MODEL_PATH}\n"
            f"History: {HISTORY_PATH}\n\n"
            "The script will not overwrite existing results. "
            "Rename or back up the existing output files "
            "before starting a new experiment."
        )

    # --------------------------------------------------------
    # Load and validate data
    # --------------------------------------------------------

    train_df, val_df = load_and_validate_dataframes()

    class_weights = calculate_class_weights(train_df)

    train_generator, val_generator = create_data_generators(
        train_df,
        val_df,
    )

    run_preflight_checks(
        train_generator,
        val_generator,
    )

    # --------------------------------------------------------
    # Build model
    # --------------------------------------------------------

    print("\nBuilding Xception model...")

    model, backbone = build_xception_model()

    compile_model(
        model,
        HEAD_LEARNING_RATE,
    )

    model.summary()

    print("\nTotal parameters:", f"{model.count_params():,}")
    print(
        "Trainable parameters:",
        f"{sum(np.prod(v.shape) for v in model.trainable_weights):,}",
    )

    # --------------------------------------------------------
    # Callbacks
    # --------------------------------------------------------

    history_saver = TrainingHistorySaver(HISTORY_PATH)

    callbacks = create_callbacks(history_saver)

    # --------------------------------------------------------
    # STAGE 1: CLASSIFICATION HEAD
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("STAGE 1: CLASSIFICATION HEAD TRAINING")
    print("=" * 70)

    model.fit(
        train_generator,

        validation_data=val_generator,

        epochs=HEAD_EPOCHS,

        class_weight=class_weights,

        callbacks=callbacks,

        verbose=1,
    )

    # --------------------------------------------------------
    # STAGE 2: FINE-TUNING
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("STAGE 2: FINE-TUNING XCEPTION")
    print("=" * 70)

    configure_fine_tuning(backbone)

    # Recompile after changing trainable layers.
    compile_model(
        model,
        FINE_TUNE_LEARNING_RATE,
    )

    model.fit(
        train_generator,

        validation_data=val_generator,

        initial_epoch=HEAD_EPOCHS,
        epochs=TOTAL_EPOCHS,

        class_weight=class_weights,

        callbacks=callbacks,

        verbose=1,
    )

    # --------------------------------------------------------
    # RELEASE TRAINING REFERENCES
    # --------------------------------------------------------

    print("\nReleasing training model references before "
          "loading the best checkpoint...")

    del model
    del backbone

    gc.collect()

    tf.keras.backend.clear_session()

    # --------------------------------------------------------
    # LOAD BEST CHECKPOINT
    # --------------------------------------------------------

    print("\nLoading best validation-accuracy checkpoint...")

    best_model = tf.keras.models.load_model(
        MODEL_PATH,
        compile=False,
    )

    compile_model(
        best_model,
        FINE_TUNE_LEARNING_RATE,
    )

    evaluation = best_model.evaluate(
        val_generator,
        verbose=1,
        return_dict=True,
    )

    # --------------------------------------------------------
    # FINAL RESULTS
    # --------------------------------------------------------

    history_data = json.loads(
        HISTORY_PATH.read_text(encoding="utf-8")
    )

    best_epoch_index = int(
        np.argmax(history_data["val_accuracy"])
    )

    best_epoch = history_data["epoch"][best_epoch_index]

    best_recorded_accuracy = (
        history_data["val_accuracy"][best_epoch_index]
    )

    print("\n" + "=" * 70)
    print("XCEPTION TRAINING COMPLETED")
    print("=" * 70)

    print(f"Epochs completed:                 "
          f"{len(history_data['epoch'])}/{TOTAL_EPOCHS}")

    print(f"Best epoch:                       {best_epoch}")

    print(f"Best recorded validation accuracy: "
          f"{best_recorded_accuracy * 100:.2f}%")

    print(f"Reloaded checkpoint accuracy:      "
          f"{evaluation['accuracy'] * 100:.2f}%")

    print(f"Reloaded checkpoint loss:          "
          f"{evaluation['loss']:.4f}")

    print("\nOUTPUT FILES")
    print("-" * 50)

    print(f"Model:   {MODEL_PATH}")
    print(f"History: {HISTORY_PATH}")

    print("\nBoth output files should now be saved successfully.")

    del best_model
    gc.collect()

    return evaluation


# ============================================================
# 13. ENTRY POINT
# ============================================================

if __name__ == "__main__":

    try:
        train_xception()

    except KeyboardInterrupt:
        print(
            "\nTraining interrupted by the user. "
            "The latest completed-epoch history remains saved."
        )
        raise

    except Exception as error:
        print("\nXCEPTION TRAINING FAILED")
        print("-" * 50)
        print(f"{type(error).__name__}: {error}")
        raise
