
"""
Model Loader
------------
Loads and caches trained traffic sign recognition models.
"""

from pathlib import Path

import streamlit as st
import tensorflow as tf

from config.settings import MODEL_CONFIGS, NUM_CLASSES


@st.cache_resource(show_spinner=False)
def load_model(model_name):
    """
    Load a trained Keras model and cache it.

    Args:
        model_name: Name of a model in MODEL_CONFIGS.

    Returns:
        Loaded TensorFlow/Keras model.
    """

    if model_name not in MODEL_CONFIGS:
        raise ValueError(
            f"Unknown model: {model_name}. "
            f"Available models: {list(MODEL_CONFIGS.keys())}"
        )

    model_path = Path(MODEL_CONFIGS[model_name]["path"])

    if not model_path.is_file():
        raise FileNotFoundError(
            f"Trained model file was not found:\n{model_path}"
        )

    try:
        model = tf.keras.models.load_model(
            model_path,
            compile=False,
        )

    except Exception as error:
        raise RuntimeError(
            f"Failed to load {model_name} from:\n{model_path}\n"
            f"Original error: {error}"
        ) from error

    output_shape = model.output_shape

    if isinstance(output_shape, list):
        raise ValueError(
            f"{model_name} has multiple outputs. "
            "A single 43-class output is required."
        )

    if output_shape[-1] != NUM_CLASSES:
        raise ValueError(
            f"{model_name} has {output_shape[-1]} output units; "
            f"expected {NUM_CLASSES}."
        )

    return model


def get_model_availability():
    """
    Check which configured model files exist.

    Returns:
        Dictionary mapping model names to availability status.
    """

    return {
        model_name: Path(config["path"]).is_file()
        for model_name, config in MODEL_CONFIGS.items()
    }


def get_model_info(model_name):
    """
    Get configuration information for a model.

    Args:
        model_name: Name of a configured model.

    Returns:
        Model configuration dictionary.
    """

    if model_name not in MODEL_CONFIGS:
        raise ValueError(
            f"Unknown model: {model_name}"
        )

    config = MODEL_CONFIGS[model_name]

    return {
        "name": model_name,
        "path": Path(config["path"]),
        "image_size": config["image_size"],
        "preprocessing": config["preprocessing"],
        "interpolation": config["interpolation"],
        "available": Path(config["path"]).is_file(),
    }
