import threading

import streamlit as st
import numpy as np

from PIL import Image, ImageOps

from config.settings import (
    SUPPORTED_IMAGE_FORMATS,
    MAX_IMAGE_SIZE_MB,
)

try:
    from streamlit_webrtc import webrtc_streamer
    WEBRTC_AVAILABLE = True
except ImportError:
    WEBRTC_AVAILABLE = False


# ============================================================
# CAMERA FRAME STORAGE
# ============================================================

class CameraFrameStore:
    """Thread-safe storage for the latest camera frame."""

    def __init__(self):
        self.lock = threading.Lock()
        self.latest_frame = None

    def update(self, frame):
        with self.lock:
            self.latest_frame = frame.copy()

    def get_latest(self):
        with self.lock:
            if self.latest_frame is None:
                return None

            return self.latest_frame.copy()

    def clear(self):
        with self.lock:
            self.latest_frame = None


def get_camera_frame_store():

    if "camera_frame_store" not in st.session_state:
        st.session_state["camera_frame_store"] = CameraFrameStore()

    return st.session_state["camera_frame_store"]


# ============================================================
# IMAGE VALIDATION
# ============================================================

def _convert_upload(uploaded_file):
    """Validate an uploaded image and convert it to RGB."""

    if uploaded_file is None:
        return None

    file_size_mb = (
        len(uploaded_file.getvalue()) / (1024 * 1024)
    )

    if file_size_mb > MAX_IMAGE_SIZE_MB:
        st.error(
            f"Image is too large. Maximum allowed size is "
            f"{MAX_IMAGE_SIZE_MB} MB."
        )
        return None

    extension = (
        uploaded_file.name.rsplit(".", 1)[-1].lower()
    )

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
            st.error(
                "Image dimensions must not exceed 5000 × 5000."
            )
            return None

        return image

    except Exception:
        st.error(
            "The uploaded file could not be read as an image."
        )
        return None


# ============================================================
# UPLOAD INPUT
# ============================================================

def render_upload_input():

    st.markdown("#### Upload an image")

    uploaded_file = st.file_uploader(
        "Choose a traffic sign image",
        type=SUPPORTED_IMAGE_FORMATS,
        key="traffic_sign_uploader",
        help=(
            f"Supported formats: "
            f"{', '.join(SUPPORTED_IMAGE_FORMATS)}. "
            f"Maximum size: {MAX_IMAGE_SIZE_MB} MB."
        ),
    )

    if uploaded_file is not None:

        image = _convert_upload(uploaded_file)

        if image is not None:
            st.session_state["traffic_sign_image"] = image
            st.session_state["traffic_sign_image_source"] = "Upload"

    return st.session_state.get("traffic_sign_image")


# ============================================================
# CAMERA INPUT
# ============================================================

def render_camera_input():
    """
    Start the device camera automatically.

    Camera selection is handled by streamlit-webrtc's
    built-in device selector inside its camera interface.
    """

    st.markdown("#### Live camera")

    if not WEBRTC_AVAILABLE:

        st.error(
            "Camera support is unavailable. "
            "Please install or update streamlit-webrtc."
        )

        st.code(
            "python -m pip install --upgrade streamlit-webrtc"
        )

        return st.session_state.get("traffic_sign_image")

    frame_store = get_camera_frame_store()

    # Clear an old frame when the camera is opened again.
    if not st.session_state.get("camera_was_active", False):
        frame_store.clear()
        st.session_state["camera_captured_image"] = None
        st.session_state["camera_was_active"] = True

    st.caption(
        "Your browser will request permission to use the camera. "
        "Allow access to start the live preview."
    )

    def video_frame_callback(frame):

        image = frame.to_ndarray(format="rgb24")

        frame_store.update(image)

        return frame

    try:

        camera_context = webrtc_streamer(
            key="traffic_sign_camera",
            video_frame_callback=video_frame_callback,
            desired_playing_state=True,
            media_stream_constraints={
                "video": True,
                "audio": False,
            },
            media_toggle_controls=False,

            # Free STUN servers.
            # No TURN account or credentials required.
            rtc_configuration={
                "iceServers": [
                    {
                        "urls": [
                            "stun:stun.l.google.com:19302"
                        ]
                    },
                    {
                        "urls": [
                            "stun:stun.cloudflare.com:3478"
                        ]
                    },
                ]
            },

            video_html_attrs={
                "autoPlay": True,
                "controls": False,
                "style": {
                    "width": "100%",
                    "borderRadius": "6px",
                    "objectFit": "cover",
                },
            },
            translations={
                "select_camera": "Switch camera",
            },
        )

    except Exception as error:

        st.error(
            "Unable to initialise the camera interface."
        )

        st.exception(error)

        return st.session_state.get("traffic_sign_image")

    # Capture and close controls.
    capture_col, close_col = st.columns(2)

    with capture_col:

        if st.button(
            "Capture image",
            type="primary",
            use_container_width=True,
            key="capture_camera_image",
            disabled=not bool(camera_context.state.playing),
        ):

            latest_frame = frame_store.get_latest()

            if latest_frame is None:

                st.warning(
                    "The camera has not supplied an image yet. "
                    "Wait a moment and try again."
                )

            else:

                captured_image = Image.fromarray(
                    np.asarray(latest_frame, dtype=np.uint8)
                ).convert("RGB")

                st.session_state["traffic_sign_image"] = (
                    captured_image
                )

                st.session_state["traffic_sign_image_source"] = (
                    "Camera"
                )

                st.session_state["camera_captured_image"] = (
                    captured_image
                )

                st.success("Image captured.")
                st.rerun()

    with close_col:

        if st.button(
            "Close camera",
            use_container_width=True,
            key="close_camera_button",
        ):

            # Do not modify image_input_method here.
            # It is already instantiated by the radio widget.
            st.session_state["camera_was_active"] = False
            st.session_state["close_camera_requested"] = True

            st.rerun()

    captured_image = st.session_state.get(
        "camera_captured_image"
    )

    if captured_image is not None:

        st.markdown("**Captured image**")

        st.image(
            captured_image,
            use_container_width=True,
        )

        if st.button(
            "Retake image",
            use_container_width=True,
            key="retake_camera_image",
        ):

            st.session_state["camera_captured_image"] = None
            frame_store.clear()
            st.rerun()

    return st.session_state.get("traffic_sign_image")


# ============================================================
# MAIN IMAGE INPUT
# ============================================================

def render_image_input():
    """
    Render the image source selector.

    Selecting Camera starts the camera automatically.
    Closing the camera returns to the source selector.
    """

    if "image_input_method" not in st.session_state:
        st.session_state["image_input_method"] = "Upload"

    method = st.radio(
        "Image source",
        options=["Upload", "Camera"],
        horizontal=True,
        key="image_input_method",
        label_visibility="collapsed",
    )

    # Handle the close request after the radio widget has
    # been instantiated. Its state is not modified here.
    if st.session_state.pop("close_camera_requested", False):

        st.session_state["camera_was_active"] = False

        return st.session_state.get("traffic_sign_image")

    if method == "Upload":

        st.session_state["camera_was_active"] = False

        return render_upload_input()

    return render_camera_input()
