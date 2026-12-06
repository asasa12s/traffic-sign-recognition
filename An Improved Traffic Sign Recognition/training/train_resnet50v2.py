
from pathlib import Path
import json
import os

import pandas as pd
import tensorflow as tf

from tensorflow.keras import Model
from tensorflow.keras.applications import ResNet50V2
from tensorflow.keras.applications.resnet_v2 import preprocess_input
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

MODEL_DIR = PROJECT_ROOT / "models" / "resnet50v2"
MODEL_PATH = MODEL_DIR / "resnet50v2.keras"
HISTORY_PATH = MODEL_DIR / "resnet50v2.history.json"

IMAGE_SIZE = (224, 224)
NUM_CLASSES = 43
BATCH_SIZE = 64

HEAD_EPOCHS = 8
FINE_TUNE_EPOCHS = 12
TOTAL_EPOCHS = HEAD_EPOCHS + FINE_TUNE_EPOCHS

HEAD_LEARNING_RATE = 0.0005
FINE_TUNE_LEARNING_RATE = 0.00001

RANDOM_SEED = 42

CLASS_IDS = [str(i) for i in range(NUM_CLASSES)]

tf.keras.utils.set_random_seed(RANDOM_SEED)


# ============================================================
# 2. CHECK FILES AND PREPARE OUTPUT DIRECTORY
# ============================================================

if not TRAIN_CSV.exists():
    raise FileNotFoundError(
        f"Training CSV not found: {TRAIN_CSV}"
    )

if not VALIDATION_CSV.exists():
    raise FileNotFoundError(
        f"Validation CSV not found: {VALIDATION_CSV}"
    )

if MODEL_PATH.exists() or HISTORY_PATH.exists():
    raise FileExistsError(
        "ResNet50V2 output files already exist.\n"
        "Move or rename the existing files before starting "
        "a new training run."
    )

MODEL_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 3. LOAD DATASET INFORMATION
# ============================================================

train_df = pd.read_csv(TRAIN_CSV)
validation_df = pd.read_csv(VALIDATION_CSV)

required_columns = {"image_path", "class_id"}

if not required_columns.issubset(train_df.columns):
    raise ValueError(
        "Training CSV must contain image_path and class_id columns."
    )

if not required_columns.issubset(validation_df.columns):
    raise ValueError(
        "Validation CSV must contain image_path and class_id columns."
    )

train_df["class_id"] = train_df["class_id"].astype(str)
validation_df["class_id"] = validation_df["class_id"].astype(str)

if len(train_df) != 8000:
    raise ValueError(
        f"Expected 8,000 training images, found {len(train_df)}."
    )

if train_df["class_id"].nunique() != NUM_CLASSES:
    raise ValueError(
        "Training dataset must contain all 43 traffic sign classes."
    )

if validation_df["class_id"].nunique() != NUM_CLASSES:
    raise ValueError(
        "Validation dataset must contain all 43 traffic sign classes."
    )

if set(train_df["class_id"].unique()) != set(CLASS_IDS):
    raise ValueError(
        "Training dataset class IDs must range from 0 to 42."
    )

if set(validation_df["class_id"].unique()) != set(CLASS_IDS):
    raise ValueError(
        "Validation dataset class IDs must range from 0 to 42."
    )

print("\nDATASET INFORMATION")
print("-" * 55)
print(f"Training images:    {len(train_df):,}")
print(f"Validation images:  {len(validation_df):,}")
print(f"Number of classes:  {NUM_CLASSES}")
print(f"Batch size:         {BATCH_SIZE}")
print(
    f"Training batches:   "
    f"{(len(train_df) + BATCH_SIZE - 1) // BATCH_SIZE}"
)
print(
    f"Validation batches: "
    f"{(len(validation_df) + BATCH_SIZE - 1) // BATCH_SIZE}"
)
print("-" * 55)


# ============================================================
# 4. CALCULATE CLASS WEIGHTS
# ============================================================

class_counts = train_df["class_id"].value_counts()

class_weights = {
    class_index: len(train_df) / (
        NUM_CLASSES * class_counts[str(class_index)]
    )
    for class_index in range(NUM_CLASSES)
}


# ============================================================
# 5. CREATE DATA GENERATORS
# ============================================================

# Moderate augmentation is applied only to training images.
# ResNet50V2 uses its own preprocessing function.

train_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input,
    rotation_range=10,
    width_shift_range=0.1,
    height_shift_range=0.1,
    zoom_range=0.1,
    shear_range=0.1,
    brightness_range=(0.9, 1.1),
    fill_mode="nearest",
)

# Validation images are not augmented.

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

if train_generator.samples != 8000:
    raise ValueError(
        "The training generator did not load all 8,000 images."
    )

if validation_generator.samples != len(validation_df):
    raise ValueError(
        "The validation generator did not load all validation images."
    )

print("\nGENERATORS READY")
print(f"Training images:    {train_generator.samples}")
print(f"Training batches:   {len(train_generator)}")
print(f"Validation images:  {validation_generator.samples}")
print(f"Validation batches: {len(validation_generator)}")


# ============================================================
# 6. BUILD RESNET50V2 MODEL
# ============================================================

def build_resnet50v2():

    inputs = Input(
        shape=(*IMAGE_SIZE, 3),
        name="input_image",
    )

    backbone = ResNet50V2(
        include_top=False,
        weights="imagenet",
        input_shape=(*IMAGE_SIZE, 3),
    )

    # Freeze the pretrained backbone during initial training.
    backbone.trainable = False

    features = backbone(
        inputs,
        training=False,
    )

    x = GlobalAveragePooling2D(
        name="global_average_pooling"
    )(features)

    x = Dense(
        512,
        activation="relu",
        kernel_regularizer=l2(0.0001),
        name="classifier_dense",
    )(x)

    x = BatchNormalization(
        name="classifier_batch_normalization"
    )(x)

    x = Dropout(
        0.5,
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
        name="ResNet50V2_Traffic_Sign_Classifier",
    )

    return model, backbone


model, backbone = build_resnet50v2()

print("\nMODEL SUMMARY")
print("-" * 55)
model.summary()
print("-" * 55)


# ============================================================
# 7. SAVE TRAINING HISTORY AFTER EVERY EPOCH
# ============================================================

class HistorySaver(Callback):

    def __init__(self, history_path, total_epochs):
        super().__init__()

        self.history_path = Path(history_path)
        self.total_epochs = total_epochs
        self.epoch_records = []

    def on_epoch_end(self, epoch, logs=None):

        logs = logs or {}

        learning_rate = self.model.optimizer.learning_rate

        if hasattr(learning_rate, "numpy"):
            learning_rate = learning_rate.numpy()

        record = {
            "epoch": int(epoch + 1),
            "accuracy": float(logs["accuracy"]),
            "val_accuracy": float(logs["val_accuracy"]),
            "loss": float(logs["loss"]),
            "val_loss": float(logs["val_loss"]),
            "learning_rate": float(learning_rate),
        }

        self.epoch_records.append(record)

        history_data = {
            "model": "ResNet50V2",
            "training_images": int(train_generator.samples),
            "validation_images": int(validation_generator.samples),
            "planned_epochs": self.total_epochs,
            "epochs_recorded": len(self.epoch_records),
            "epochs": self.epoch_records,
        }

        temporary_path = self.history_path.with_suffix(".tmp")

        with open(
            temporary_path,
            "w",
            encoding="utf-8",
        ) as file:
            json.dump(history_data, file, indent=4)

        # Safely replace the previous history file.
        os.replace(
            temporary_path,
            self.history_path,
        )

        print(
            f"\nTraining history saved: "
            f"{len(self.epoch_records)}/{self.total_epochs} epochs"
        )


history_saver = HistorySaver(
    HISTORY_PATH,
    TOTAL_EPOCHS,
)


# ============================================================
# 8. CREATE CALLBACKS
# ============================================================

checkpoint_callback = ModelCheckpoint(
    filepath=str(MODEL_PATH),
    monitor="val_accuracy",
    mode="max",
    save_best_only=True,
    verbose=1,
)

head_lr_callback = ReduceLROnPlateau(
    monitor="val_loss",
    factor=0.5,
    patience=2,
    min_lr=1e-7,
    verbose=1,
)

fine_tune_lr_callback = ReduceLROnPlateau(
    monitor="val_loss",
    factor=0.5,
    patience=2,
    min_lr=1e-7,
    verbose=1,
)


# ============================================================
# 9. STAGE ONE: TRAIN CLASSIFICATION HEAD
# ============================================================

print("\n" + "=" * 65)
print("STAGE 1: TRAINING CLASSIFICATION HEAD")
print("=" * 65)

model.compile(
    optimizer=Adam(
        learning_rate=HEAD_LEARNING_RATE
    ),
    loss="categorical_crossentropy",
    metrics=["accuracy"],
)

stage_one_history = model.fit(
    train_generator,
    validation_data=validation_generator,
    epochs=HEAD_EPOCHS,
    class_weight=class_weights,
    callbacks=[
        checkpoint_callback,
        head_lr_callback,
        history_saver,
    ],
    verbose=1,
)

if len(stage_one_history.epoch) != HEAD_EPOCHS:
    raise RuntimeError(
        "Stage 1 did not complete all planned epochs."
    )


# ============================================================
# 10. STAGE TWO: FINE-TUNE FINAL RESNET BLOCK
# ============================================================

print("\n" + "=" * 65)
print("STAGE 2: FINE-TUNING RESNET50V2")
print("=" * 65)

# Unfreeze the backbone, then selectively enable its final block.
backbone.trainable = True

for layer in backbone.layers:

    if isinstance(layer, BatchNormalization):
        layer.trainable = False

    elif layer.name.startswith("conv5_"):
        layer.trainable = True

    else:
        layer.trainable = False


trainable_layers = [
    layer.name
    for layer in backbone.layers
    if layer.trainable
]

if not trainable_layers:
    raise RuntimeError(
        "No ResNet50V2 backbone layers were enabled for fine-tuning."
    )

print(
    f"Trainable backbone layers: {len(trainable_layers)}"
)
print("Batch normalization layers remain frozen.")

# Recompile after changing trainable layers.
model.compile(
    optimizer=Adam(
        learning_rate=FINE_TUNE_LEARNING_RATE
    ),
    loss="categorical_crossentropy",
    metrics=["accuracy"],
)

stage_two_history = model.fit(
    train_generator,
    validation_data=validation_generator,
    initial_epoch=HEAD_EPOCHS,
    epochs=TOTAL_EPOCHS,
    class_weight=class_weights,
    callbacks=[
        checkpoint_callback,
        fine_tune_lr_callback,
        history_saver,
    ],
    verbose=1,
)

if len(stage_two_history.epoch) != FINE_TUNE_EPOCHS:
    raise RuntimeError(
        "Stage 2 did not complete all planned epochs."
    )


# ============================================================
# 11. VERIFY TRAINING COMPLETION
# ============================================================

if len(history_saver.epoch_records) != TOTAL_EPOCHS:
    raise RuntimeError(
        f"Expected {TOTAL_EPOCHS} recorded epochs, "
        f"but found {len(history_saver.epoch_records)}."
    )

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        "The best ResNet50V2 model checkpoint was not created."
    )

print("\n" + "=" * 65)
print("RESNET50V2 TRAINING COMPLETED SUCCESSFULLY")
print("=" * 65)


# ============================================================
# 12. LOAD BEST MODEL AND EVALUATE
# ============================================================

print("\nLoading the best saved ResNet50V2 model...")

best_model = tf.keras.models.load_model(
    MODEL_PATH
)

print("\nEvaluating on validation data...")

validation_loss, validation_accuracy = best_model.evaluate(
    validation_generator,
    verbose=1,
)

best_epoch = max(
    history_saver.epoch_records,
    key=lambda item: item["val_accuracy"],
)


# ============================================================
# 13. DISPLAY FINAL RESULTS
# ============================================================

print("\n" + "=" * 65)
print("RESNET50V2 FINAL RESULTS")
print("=" * 65)

print(f"Completed epochs:          {TOTAL_EPOCHS}")
print(f"Best epoch:                {best_epoch['epoch']}")

print(
    f"Best validation accuracy:  "
    f"{best_epoch['val_accuracy'] * 100:.2f}%"
)

print(
    f"Best validation loss:      "
    f"{best_epoch['val_loss']:.4f}"
)

print(
    f"Reloaded model accuracy:   "
    f"{validation_accuracy * 100:.2f}%"
)

print(
    f"Reloaded model loss:       "
    f"{validation_loss:.4f}"
)

print("\nSAVED FILES")
print("-" * 65)
print(f"Model:   {MODEL_PATH}")
print(f"History: {HISTORY_PATH}")
print("=" * 65)
