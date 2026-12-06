
from pathlib import Path


# ============================================================
# PROJECT DIRECTORIES
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

APPLICATION_DIR = PROJECT_ROOT / "application"
ASSETS_DIR = APPLICATION_DIR / "assets"


# ============================================================
# APPLICATION SETTINGS
# ============================================================

APP_TITLE = "Traffic Sign Recognition"

APP_DESCRIPTION = (
    "An Improved Traffic Sign Recognition System "
    "using Deep Learning."
)

NUM_CLASSES = 43

SUPPORTED_IMAGE_FORMATS = [
    "jpg",
    "jpeg",
    "png",
    "bmp",
    "webp",
]


# ============================================================
# MODEL CONFIGURATIONS
# ============================================================

MODEL_CONFIGS = {

    "Custom CNN": {
        "path": PROJECT_ROOT / "models" / "custom_cnn" / "custom.keras",
        "image_size": (30, 30),
        "preprocessing": "rescale",
        "interpolation": "nearest",
    },

    "VGG16": {
        "path": PROJECT_ROOT / "models" / "vgg16" / "vgg16.keras",
        "image_size": (224, 224),
        "preprocessing": "vgg16",
        "interpolation": "nearest",
    },

    "DenseNet121": {
        "path": PROJECT_ROOT / "models" / "densenet121" / "densenet121.keras",
        "image_size": (224, 224),
        "preprocessing": "densenet",
        "interpolation": "bilinear",
    },

    "DenseNet201": {
        "path": PROJECT_ROOT / "models" / "densenet201" / "densenet201.keras",
        "image_size": (224, 224),
        "preprocessing": "densenet",
        "interpolation": "bilinear",
    },

    "ResNet50V2": {
        "path": PROJECT_ROOT / "models" / "resnet50v2" / "resnet50v2.keras",
        "image_size": (224, 224),
        "preprocessing": "resnet50v2",
        "interpolation": "bilinear",
    },

    "InceptionV3": {
        "path": PROJECT_ROOT / "models" / "inceptionv3" / "inceptionv3.keras",
        "image_size": (299, 299),
        "preprocessing": "inceptionv3",
        "interpolation": "bilinear",
    },

    "MobileNetV2": {
        "path": PROJECT_ROOT / "models" / "mobilenetv2" / "mobilenetv2.keras",
        "image_size": (224, 224),
        "preprocessing": "mobilenetv2",
        "interpolation": "bilinear",
    },

    "Xception": {
        "path": PROJECT_ROOT / "models" / "xception" / "xception.keras",
        "image_size": (299, 299),
        "preprocessing": "xception",
        "interpolation": "nearest",
    },

}


# ============================================================
# MODEL SELECTION
# ============================================================

AVAILABLE_MODELS = list(MODEL_CONFIGS.keys())

DEFAULT_MODEL = "Custom CNN"

TOP_K_PREDICTIONS = 3


# ============================================================
# IMAGE SETTINGS
# ============================================================

MAX_IMAGE_SIZE_MB = 10

MAX_IMAGE_DIMENSION = 5000


# ============================================================
# CONFIGURATION VALIDATION
# ============================================================

def validate_model_configuration():
    """Validate all configured model settings."""

    if len(MODEL_CONFIGS) != 8:
        raise ValueError(
            "Expected exactly 8 model configurations."
        )

    required_keys = {
        "path",
        "image_size",
        "preprocessing",
        "interpolation",
    }

    allowed_preprocessing = {
        "rescale",
        "vgg16",
        "densenet",
        "resnet50v2",
        "inceptionv3",
        "mobilenetv2",
        "xception",
    }

    allowed_interpolation = {
        "nearest",
        "bilinear",
    }

    for model_name, config in MODEL_CONFIGS.items():

        missing_keys = required_keys - set(config.keys())

        if missing_keys:
            raise ValueError(
                f"{model_name} configuration is missing: "
                f"{missing_keys}"
            )

        if config["preprocessing"] not in allowed_preprocessing:
            raise ValueError(
                f"Invalid preprocessing method for {model_name}."
            )

        if config["interpolation"] not in allowed_interpolation:
            raise ValueError(
                f"Invalid interpolation method for {model_name}."
            )

        image_size = config["image_size"]

        if (
            not isinstance(image_size, (tuple, list))
            or len(image_size) != 2
            or not all(
                isinstance(value, int) and value > 0
                for value in image_size
            )
        ):
            raise ValueError(
                f"Invalid image size for {model_name}."
            )

    if DEFAULT_MODEL not in MODEL_CONFIGS:
        raise ValueError(
            "Default model is not present in MODEL_CONFIGS."
        )


validate_model_configuration()
