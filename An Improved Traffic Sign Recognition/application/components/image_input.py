import streamlit as st
from PIL import Image, ImageOps

from config.settings import (
    SUPPORTED_IMAGE_FORMATS,
    MAX_IMAGE_SIZE_MB,
)


def _convert_upload(uploaded_file):
    """Validate an uploaded image and convert it to RGB."""

    if uploaded_file is None:
        return None

    file_size_mb = len(uploaded_file.getvalue()) / (1024 * 1024)

    if file_size_mb > MAX_IMAGE_SIZE_MB:
        st.error(
            f"Image is too large. Maximum allowed size is "
            f"{MAX_IMAGE_SIZE_MB} MB."
        )
        return None

    extension = uploaded_file.name.rsplit(".", 1)[-1].lower()

    if extension not in SUPPORTED_IMAGE_FORMATS:
        allowed = ", ".join(SUPPORTED_IMAGE_FORMATS)
        st.error(
            f"Unsupported image format. Supported formats: {allowed}"
        )
        return None

    try:
        uploaded_file.seek(0)

        with Image.open(uploaded_file) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")

        if image.width > 5000 or image.height > 5000:
            st.error("Image dimensions must not exceed 5000 × 5000.")
            return None

        return image

    except Exception:
        st.error("The uploaded file could not be read as an image.")
        return None


def render_upload_input():
    """Render the image upload interface."""

    st.markdown("#### Upload an image")

    uploaded_file = st.file_uploader(
        "Choose a traffic sign image",
        type=SUPPORTED_IMAGE_FORMATS,
        key="traffic_sign_uploader",
        help=(
            f"Supported formats: {', '.join(SUPPORTED_IMAGE_FORMATS)}. "
            f"Maximum size: {MAX_IMAGE_SIZE_MB} MB."
        ),
    )

    if uploaded_file is not None:
        image = _convert_upload(uploaded_file)

        if image is not None:
            st.session_state["traffic_sign_image"] = image
            st.session_state["traffic_sign_image_source"] = "Upload"

    return st.session_state.get("traffic_sign_image")


def render_camera_input():
    """Capture a traffic sign using the browser's native camera."""

    st.markdown("#### Live camera")

    st.caption(
        "Use your device camera to photograph a traffic sign. "
        "The captured image will be available for recognition."
    )

    camera_image = st.camera_input(
        "Take a picture of a traffic sign",
        key="traffic_sign_native_camera",
    )

    if camera_image is not None:
        image = _convert_upload(camera_image)

        if image is not None:
            st.session_state["traffic_sign_image"] = image
            st.session_state["traffic_sign_image_source"] = "Camera"

            st.success("Camera image captured successfully.")

    return st.session_state.get("traffic_sign_image")


def render_image_input():
    """Render the image source selector."""

    method = st.radio(
        "Image source",
        options=["Upload", "Camera"],
        horizontal=True,
        key="image_input_method",
        label_visibility="collapsed",
    )

    if method == "Upload":
        return render_upload_input()

    return render_camera_input()
