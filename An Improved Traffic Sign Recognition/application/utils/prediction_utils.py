
"""
Prediction Utilities
--------------------
Runs traffic sign predictions and formats the results.
"""

import numpy as np

from config.class_name import get_class_name
from config.settings import NUM_CLASSES, TOP_K_PREDICTIONS


def predict_image(model, processed_image, top_k=TOP_K_PREDICTIONS):
    """
    Predict the traffic sign shown in a preprocessed image.

    Args:
        model: Loaded Keras classification model.
        processed_image: Preprocessed image with batch dimension.
        top_k: Number of highest-confidence predictions to return.

    Returns:
        Dictionary containing the predicted class, confidence
        and top-k predictions.
    """

    if model is None:
        raise ValueError("A valid trained model is required.")

    if not isinstance(processed_image, np.ndarray):
        raise TypeError(
            "processed_image must be a NumPy array."
        )

    if processed_image.ndim != 4 or processed_image.shape[0] != 1:
        raise ValueError(
            "Expected one preprocessed image with shape "
            "(1, height, width, channels)."
        )

    if not np.isfinite(processed_image).all():
        raise ValueError(
            "The input image contains invalid numerical values."
        )

    if not isinstance(top_k, int) or not 1 <= top_k <= NUM_CLASSES:
        raise ValueError(
            f"top_k must be an integer between 1 and {NUM_CLASSES}."
        )

    try:
        predictions = model.predict(
            processed_image,
            verbose=0,
        )

    except Exception as error:
        raise RuntimeError(
            f"Model prediction failed: {error}"
        ) from error

    predictions = np.asarray(predictions)

    if predictions.shape != (1, NUM_CLASSES):
        raise ValueError(
            f"Unexpected model output shape: {predictions.shape}. "
            f"Expected (1, {NUM_CLASSES})."
        )

    scores = predictions[0].astype(np.float64)

    if not np.isfinite(scores).all():
        raise ValueError(
            "The model returned invalid prediction scores."
        )

    if np.any(scores < 0) or np.any(scores > 1):
        raise ValueError(
            "The model output is outside the expected probability range."
        )

    if not np.isclose(np.sum(scores), 1.0, atol=1e-3):
        raise ValueError(
            "The model output does not sum to approximately 1. "
            "Expected softmax probabilities."
        )

    top_indices = np.argsort(scores)[::-1][:top_k]

    top_predictions = []

    for class_id in top_indices:

        confidence = float(scores[class_id])

        top_predictions.append({
            "class_id": int(class_id),
            "class_name": get_class_name(int(class_id)),
            "confidence": confidence,
            "confidence_percent": confidence * 100,
        })

    best_prediction = top_predictions[0]

    return {
        "class_id": best_prediction["class_id"],
        "class_name": best_prediction["class_name"],
        "confidence": best_prediction["confidence"],
        "confidence_percent": best_prediction["confidence_percent"],
        "top_predictions": top_predictions,
    }
