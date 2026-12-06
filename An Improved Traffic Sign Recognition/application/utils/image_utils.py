
"""
Image Processing Utilities
--------------------------
Loads, validates, resizes and preprocesses images
according to each trained model's configuration.
"""

import numpy as np

from PIL import Image, UnidentifiedImageError

from tensorflow.keras.applications.vgg16 import (
    preprocess_input as vgg16_preprocess
)

from tensorflow.keras.applications.densenet import (
    preprocess_input as densenet_preprocess
)

from tensorflow.keras.applications.resnet_v2 import (
    preprocess_input as resnet50v2_preprocess
)

from tensorflow.keras.applications.inception_v3 import (
    preprocess_input as inceptionv3_preprocess
)

from tensorflow.keras.applications.mobilenet_v2 import (
    preprocess_input as mobilenetv2_preprocess
)

from tensorflow.keras.applications.xception import (
    preprocess_input as xception_preprocess
)


# ============================================================
# IMAGE LOADING
# ============================================================

def load_image(image_source):
    """
    Load an image and convert it to RGB.

    Args:
        image_source: Image path, uploaded file or PIL image.

    Returns:
        RGB PIL image.
    """

    try:

        if isinstance(image_source, Image.Image):
            image = image_source.copy()

        else:

            with Image.open(image_source) as source:
                source.load()
                image = source.copy()

        image = image.convert("RGB")

        if image.width <= 0 or image.height <= 0:
            raise ValueError("Image dimensions are invalid.")

        return image

    except (UnidentifiedImageError, OSError) as error:

        raise ValueError(
            "The supplied file is not a valid or supported image."
        ) from error


# ============================================================
# IMAGE RESIZING
# ============================================================

INTERPOLATION_METHODS = {
    "nearest": Image.Resampling.NEAREST,
    "bilinear": Image.Resampling.BILINEAR,
}


def resize_image(image, image_size, interpolation="bilinear"):
    """
    Resize an image using the interpolation method
    specified by the model configuration.

    Args:
        image: RGB PIL image.
        image_size: (height, width) tuple.
        interpolation: 'nearest' or 'bilinear'.

    Returns:
        Resized RGB PIL image.
    """

    if not isinstance(image, Image.Image):
        raise TypeError("Expected a PIL image.")

    if (
        not isinstance(image_size, (tuple, list))
        or len(image_size) != 2
        or not all(
            isinstance(value, int) and value > 0
            for value in image_size
        )
    ):
        raise ValueError(
            "image_size must contain two positive integers."
        )

    if interpolation not in INTERPOLATION_METHODS:
        raise ValueError(
            f"Unsupported interpolation method: {interpolation}"
        )

    height, width = image_size

    return image.resize(
        (width, height),
        resample=INTERPOLATION_METHODS[interpolation],
    )


# ============================================================
# MODEL PREPROCESSING FUNCTIONS
# ============================================================

PREPROCESSING_FUNCTIONS = {
    "rescale": None,
    "vgg16": vgg16_preprocess,
    "densenet": densenet_preprocess,
    "resnet50v2": resnet50v2_preprocess,
    "inceptionv3": inceptionv3_preprocess,
    "mobilenetv2": mobilenetv2_preprocess,
    "xception": xception_preprocess,
}


# ============================================================
# IMAGE PREPROCESSING
# ============================================================

def preprocess_image(image, model_config):
    """
    Apply the exact configured preprocessing method
    and image dimensions for a particular model.

    Args:
        image: RGB PIL image.
        model_config: Model configuration dictionary.

    Returns:
        Preprocessed NumPy array with batch dimension.
    """

    if not isinstance(image, Image.Image):
        raise TypeError("Expected a PIL image.")

    if not isinstance(model_config, dict):
        raise TypeError(
            "Model configuration must be a dictionary."
        )

    required_keys = (
        "image_size",
        "preprocessing",
        "interpolation",
    )

    for key in required_keys:

        if key not in model_config:
            raise ValueError(
                f"Model configuration is missing '{key}'."
            )

    preprocessing_name = model_config["preprocessing"]

    if preprocessing_name not in PREPROCESSING_FUNCTIONS:
        raise ValueError(
            f"Unsupported preprocessing method: {preprocessing_name}"
        )

    resized_image = resize_image(
        image=image,
        image_size=model_config["image_size"],
        interpolation=model_config["interpolation"],
    )

    image_array = np.asarray(
        resized_image,
        dtype=np.float32,
    )

    image_array = np.expand_dims(
        image_array,
        axis=0,
    )

    if preprocessing_name == "rescale":

        image_array = image_array / 255.0

    else:

        preprocessing_function = PREPROCESSING_FUNCTIONS[
            preprocessing_name
        ]

        image_array = preprocessing_function(
            image_array
        )

    if not np.isfinite(image_array).all():
        raise ValueError(
            "Preprocessing produced invalid numerical values."
        )

    return image_array


# ============================================================
# COMPLETE IMAGE PREPARATION
# ============================================================

def prepare_image(image_source, model_config):
    """
    Load and preprocess an image for model prediction.

    Returns:
        original_image: RGB PIL image for display.
        processed_image: Preprocessed NumPy array for prediction.
    """

    original_image = load_image(image_source)

    processed_image = preprocess_image(
        original_image,
        model_config,
    )

    return original_image, processed_image
