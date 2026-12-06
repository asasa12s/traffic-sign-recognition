
"""
GTSRB Traffic Sign Class Names

Maps the 43 GTSRB class IDs (0–42) to their corresponding
traffic sign names.

The dictionary order follows the original GTSRB class IDs.
"""

CLASS_NAMES = {
    0: "Speed limit (20 km/h)",
    1: "Speed limit (30 km/h)",
    2: "Speed limit (50 km/h)",
    3: "Speed limit (60 km/h)",
    4: "Speed limit (70 km/h)",
    5: "Speed limit (80 km/h)",
    6: "End of speed limit (80 km/h)",
    7: "Speed limit (100 km/h)",
    8: "Speed limit (120 km/h)",
    9: "No passing",
    10: "No passing for vehicles over 3.5 tonnes",
    11: "Right-of-way at the next intersection",
    12: "Priority road",
    13: "Yield",
    14: "Stop",
    15: "No vehicles",
    16: "Vehicles over 3.5 tonnes prohibited",
    17: "No entry",
    18: "General caution",
    19: "Dangerous curve to the left",
    20: "Dangerous curve to the right",
    21: "Double curve",
    22: "Bumpy road",
    23: "Slippery road",
    24: "Road narrows on the right",
    25: "Road work",
    26: "Traffic signals",
    27: "Pedestrians",
    28: "Children crossing",
    29: "Bicycles crossing",
    30: "Beware of ice/snow",
    31: "Wild animals crossing",
    32: "End of all speed and passing limits",
    33: "Turn right ahead",
    34: "Turn left ahead",
    35: "Ahead only",
    36: "Go straight or right",
    37: "Go straight or left",
    38: "Keep right",
    39: "Keep left",
    40: "Roundabout mandatory",
    41: "End of no passing",
    42: "End of no passing by vehicles over 3.5 tonnes",
}


# Number of traffic sign categories
NUM_CLASSES = len(CLASS_NAMES)


def get_class_name(class_id: int) -> str:
    """
    Return the traffic sign name for a given class ID.

    Args:
        class_id: Integer class ID from 0 to 42.

    Returns:
        Corresponding traffic sign name.

    Raises:
        ValueError: If the class ID is invalid.
    """
    if class_id not in CLASS_NAMES:
        raise ValueError(
            f"Invalid traffic sign class ID: {class_id}. "
            f"Expected an integer between 0 and {NUM_CLASSES - 1}."
        )

    return CLASS_NAMES[class_id]
