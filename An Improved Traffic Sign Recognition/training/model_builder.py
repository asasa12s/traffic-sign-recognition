
import tensorflow as tf
from tensorflow.keras import layers, models, regularizers

from tensorflow.keras.applications import (
    VGG16,
    DenseNet121,
    DenseNet201,
    ResNet50V2,
    InceptionV3,
    Xception,
    MobileNetV2,
)


# ============================================================
# GLOBAL CONFIGURATION
# ============================================================

INPUT_SHAPE = (30, 30, 3)
NUM_CLASSES = 43

L2_STRENGTH = 0.0001


# ============================================================
# CONVOLUTIONAL BLOCK
# ============================================================

def convolutional_block(
    inputs,
    filters,
    dropout_rate=0.0
):

    x = layers.Conv2D(
        filters,
        kernel_size=3,
        padding="same",
        use_bias=False,
        kernel_regularizer=regularizers.l2(L2_STRENGTH)
    )(inputs)

    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)

    x = layers.Conv2D(
        filters,
        kernel_size=3,
        padding="same",
        use_bias=False,
        kernel_regularizer=regularizers.l2(L2_STRENGTH)
    )(x)

    x = layers.BatchNormalization()(x)

    # Residual connection
    shortcut = layers.Conv2D(
        filters,
        kernel_size=1,
        padding="same",
        use_bias=False
    )(inputs)

    shortcut = layers.BatchNormalization()(shortcut)

    x = layers.Add()([x, shortcut])
    x = layers.Activation("relu")(x)

    x = layers.MaxPooling2D(pool_size=2)(x)

    if dropout_rate > 0:
        x = layers.Dropout(dropout_rate)(x)

    return x


# ============================================================
# IMPROVED CUSTOM CNN
# ============================================================

def build_custom_cnn():

    inputs = layers.Input(shape=INPUT_SHAPE)

    # Block 1
    x = convolutional_block(
        inputs,
        filters=32,
        dropout_rate=0.10
    )

    # Block 2
    x = convolutional_block(
        x,
        filters=64,
        dropout_rate=0.15
    )

    # Block 3
    x = convolutional_block(
        x,
        filters=128,
        dropout_rate=0.20
    )

    # Block 4
    x = convolutional_block(
        x,
        filters=256,
        dropout_rate=0.25
    )

    # Feature aggregation
    x = layers.GlobalAveragePooling2D()(x)

    # Classification head
    x = layers.Dense(
        256,
        activation="relu",
        kernel_regularizer=regularizers.l2(L2_STRENGTH)
    )(x)

    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.40)(x)

    outputs = layers.Dense(
        NUM_CLASSES,
        activation="softmax",
        name="predictions"
    )(x)

    return models.Model(
        inputs=inputs,
        outputs=outputs,
        name="Improved_Custom_CNN"
    )


# ============================================================
# SHARED TRANSFER LEARNING CLASSIFIER
# ============================================================

def build_transfer_model(
    base_model,
    model_name,
    fine_tune_layers=20,
    dropout_rate=0.4
):

    if fine_tune_layers == 0:

        base_model.trainable = False

    else:

        base_model.trainable = True

        for layer in base_model.layers[:-fine_tune_layers]:
            layer.trainable = False

    inputs = layers.Input(shape=INPUT_SHAPE)

    resize_height = base_model.input_shape[1]
    resize_width = base_model.input_shape[2]

    x = layers.Resizing(
        resize_height,
        resize_width
    )(inputs)

    x = base_model(x, training=False)

    x = layers.GlobalAveragePooling2D()(x)

    x = layers.Dense(512, activation="relu")(x)
    x = layers.Dropout(dropout_rate)(x)

    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(dropout_rate)(x)

    outputs = layers.Dense(
        NUM_CLASSES,
        activation="softmax"
    )(x)

    return models.Model(
        inputs,
        outputs,
        name=model_name
    )


# ============================================================
# VGG16
# ============================================================

def build_vgg16():

    base_model = VGG16(
        weights="imagenet",
        include_top=False,
        input_shape=(224, 224, 3)
    )

    return build_transfer_model(
        base_model,
        "VGG16",
        fine_tune_layers=6,
        dropout_rate=0.3
    )


# ============================================================
# DENSENET121
# ============================================================

def build_densenet121():

    base_model = DenseNet121(
        weights="imagenet",
        include_top=False,
        input_shape=(224, 224, 3)
    )

    return build_transfer_model(
        base_model,
        "DenseNet121"
    )


# ============================================================
# DENSENET201
# ============================================================

def build_densenet201():

    base_model = DenseNet201(
        weights="imagenet",
        include_top=False,
        input_shape=(224, 224, 3)
    )

    return build_transfer_model(
        base_model,
        "DenseNet201"
    )


# ============================================================
# RESNET50V2
# ============================================================

def build_resnet50v2():

    base_model = ResNet50V2(
        weights="imagenet",
        include_top=False,
        input_shape=(224, 224, 3)
    )

    return build_transfer_model(
        base_model,
        "ResNet50V2"
    )


# ============================================================
# INCEPTIONV3
# ============================================================

def build_inceptionv3():

    base_model = InceptionV3(
        weights="imagenet",
        include_top=False,
        input_shape=(299, 299, 3)
    )

    return build_transfer_model(
        base_model,
        "InceptionV3"
    )


# ============================================================
# XCEPTION
# ============================================================

def build_xception():

    base_model = Xception(
        weights="imagenet",
        include_top=False,
        input_shape=(299, 299, 3)
    )

    return build_transfer_model(
        base_model,
        "Xception"
    )


# ============================================================
# MOBILENETV2
# ============================================================

def build_mobilenet():

    base_model = MobileNetV2(
        weights="imagenet",
        include_top=False,
        input_shape=(224, 224, 3)
    )

    return build_transfer_model(
        base_model,
        "MobileNetV2",
        fine_tune_layers=0
    )


# ============================================================
# MAIN MODEL BUILDER
# ============================================================

def build_model(model_name):

    model_name = model_name.lower().strip()

    model_builders = {
        "custom_cnn": build_custom_cnn,
        "vgg16": build_vgg16,
        "densenet121": build_densenet121,
        "densenet201": build_densenet201,
        "resnet50v2": build_resnet50v2,
        "inceptionv3": build_inceptionv3,
        "xception": build_xception,
        "mobilenet": build_mobilenet,
    }

    if model_name not in model_builders:

        raise ValueError(
            f"Unknown model: {model_name}. "
            f"Available models: {list(model_builders.keys())}"
        )

    return model_builders[model_name]()
