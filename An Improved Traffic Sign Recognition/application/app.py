
"""An Improved Traffic Sign Recognition - Streamlit application."""

import sys
import logging
from pathlib import Path

import streamlit as st
import pandas as pd


# ============================================================
# PROJECT PATH AND PAGE CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

st.set_page_config(
    page_title="Traffic Sign Recognition",
    page_icon="🛑",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# PROJECT IMPORTS
# ============================================================

try:
    from config.settings import (
        APP_DESCRIPTION,
        MODEL_CONFIGS,
        DEFAULT_MODEL,
    )

    from application.components.image_input import (
        render_image_input,
    )

    from application.components.prediction_result import (
        render_prediction_result,
    )

    from application.utils.image_utils import (
        prepare_image,
        load_image,
    )

    from application.utils.model_loader import (
        load_model,
        get_model_availability,
    )

    from application.utils.prediction_utils import (
        predict_image,
    )

except Exception as error:
    st.error("Application initialization failed.")
    st.exception(error)
    st.stop()


logger = logging.getLogger(__name__)


# ============================================================
# CSS
# ============================================================

def load_css():
    css_path = (
        PROJECT_ROOT
        / "application"
        / "assets"
        / "style.css"
    )

    if css_path.is_file():
        css = css_path.read_text(encoding="utf-8")
        st.markdown(
            f"<style>{css}</style>",
            unsafe_allow_html=True,
        )


# ============================================================
# HEADER
# ============================================================

def render_dashboard_header():
    st.markdown(
        """
        <div class="main-header">
            <div class="header-eyebrow">
                DEEP LEARNING APPLICATION
            </div>
            <div class="main-title">
                Traffic Sign Recognition
            </div>
            <div class="header-description">
                An Improved Traffic Sign Recognition System
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ============================================================
# NAVIGATION
# ============================================================

def render_navigation():

    if "active_section" not in st.session_state:
        st.session_state.active_section = "Recognition"

    sections = [
        "Recognition",
        "Model Comparison",
        "About",
    ]

    columns = st.columns(3, gap="small")

    for column, section in zip(columns, sections):
        with column:
            is_active = (
                st.session_state.active_section == section
            )

            if st.button(
                section,
                key=f"navigation_{section}",
                type="primary" if is_active else "secondary",
                use_container_width=True,
            ):
                st.session_state.active_section = section
                st.rerun()

    return st.session_state.active_section


# ============================================================
# MODEL SELECTION
# ============================================================

def render_model_selection():

    st.sidebar.markdown("## Model Configuration")

    availability = get_model_availability()

    available_models = [
        name
        for name, available in availability.items()
        if available
    ]

    unavailable_models = [
        name
        for name, available in availability.items()
        if not available
    ]

    if not available_models:
        st.sidebar.error("No trained models were found.")
        return None, []

    default_model = (
        DEFAULT_MODEL
        if DEFAULT_MODEL in available_models
        else available_models[0]
    )

    selected_model = st.sidebar.selectbox(
        "Select recognition model",
        options=available_models,
        index=available_models.index(default_model),
        key="selected_model",
    )

    config = MODEL_CONFIGS[selected_model]

    st.sidebar.divider()
    st.sidebar.markdown("### Selected Model")
    st.sidebar.write(f"**{selected_model}**")

    st.sidebar.caption(
        f"Input resolution: "
        f"{config['image_size'][0]} × "
        f"{config['image_size'][1]}"
    )

    st.sidebar.caption(
        f"Preprocessing: {config['preprocessing']}"
    )

    st.sidebar.divider()
    st.sidebar.markdown("### Available Models")

    for name in available_models:
        st.sidebar.write(f"• {name}")

    if unavailable_models:
        with st.sidebar.expander(
            f"Unavailable models ({len(unavailable_models)})"
        ):
            for name in unavailable_models:
                st.write(name)

    return selected_model, available_models


# ============================================================
# PREDICTION HELPERS
# ============================================================

def prepare_selected_image(image_file, model_name):
    return prepare_image(
        image_source=image_file,
        model_config=MODEL_CONFIGS[model_name],
    )


def run_single_prediction(model_name, image_file):

    _, processed_image = prepare_selected_image(
        image_file,
        model_name,
    )

    model = load_model(model_name)

    return predict_image(
        model=model,
        processed_image=processed_image,
    )


def run_model_comparison(image_file, available_models):

    comparison_results = []

    progress = st.progress(0)
    status = st.empty()

    total = len(available_models)

    for index, model_name in enumerate(available_models):

        status.write(
            f"Analysing {model_name} "
            f"({index + 1}/{total})..."
        )

        try:
            _, processed_image = prepare_selected_image(
                image_file,
                model_name,
            )

            model = load_model(model_name)

            result = predict_image(
                model=model,
                processed_image=processed_image,
            )

            comparison_results.append({
                "Model": model_name,
                "Predicted Sign": result["class_name"],
                "Class ID": result["class_id"],
                "Confidence (%)": round(
                    result["confidence_percent"],
                    2,
                ),
                "Status": "Successful",
            })

        except Exception as error:
            logger.exception(
                "Prediction failed for %s",
                model_name,
            )

            comparison_results.append({
                "Model": model_name,
                "Predicted Sign": "Prediction failed",
                "Class ID": None,
                "Confidence (%)": None,
                "Status": str(error),
            })

        progress.progress((index + 1) / total)

    progress.empty()
    status.empty()

    return comparison_results


# ============================================================
# COMPARISON RESULTS
# ============================================================

def render_comparison_results(results):

    successful = [
        item for item in results
        if item["Status"] == "Successful"
    ]

    failed = [
        item for item in results
        if item["Status"] != "Successful"
    ]

    if not successful:
        st.error("No models completed prediction.")
        return

    dataframe = pd.DataFrame(successful)

    st.markdown("### Prediction Results")

    st.dataframe(
        dataframe[
            [
                "Model",
                "Predicted Sign",
                "Class ID",
                "Confidence (%)",
            ]
        ],
        hide_index=True,
        use_container_width=True,
    )

    st.markdown("### Confidence Comparison")

    st.bar_chart(
        dataframe.set_index("Model")[
            ["Confidence (%)"]
        ],
        horizontal=True,
    )

    st.markdown("### Model Agreement")

    counts = dataframe["Predicted Sign"].value_counts()

    if len(counts) == 1:
        st.success(
            "All successfully evaluated models "
            "predicted the same traffic sign."
        )
    else:
        st.info(
            "The models produced different predictions."
        )

        for prediction, count in counts.items():
            st.write(f"**{prediction}:** {count} model(s)")

    if failed:
        with st.expander(
            f"Failed predictions ({len(failed)})"
        ):
            for item in failed:
                st.error(
                    f"{item['Model']}: {item['Status']}"
                )

    st.caption(
        "Confidence is model-generated probability, not "
        "validation accuracy. Scores from different "
        "architectures may not be directly comparable."
    )


# ============================================================
# RECOGNITION SECTION
# ============================================================

def render_recognition_section(selected_model):

    st.markdown("## Traffic Sign Recognition")

    st.caption(
        "Upload an image or use your device camera "
        "to identify a traffic sign."
    )

    left, right = st.columns([1, 1], gap="large")

    with left:
        st.markdown("### Image Input")
        image_file = render_image_input()

    with right:
        st.markdown("### Image Preview")

        if image_file is not None:
            try:
                preview = load_image(image_file)

                st.image(
                    preview,
                    use_container_width=True,
                )

            except Exception as error:
                st.error("Unable to display the selected image.")
                st.exception(error)
                return

        else:
            st.markdown(
                """
                <div class="preview-placeholder">
                    <div class="placeholder-title">
                        Image Preview
                    </div>
                    <div class="placeholder-description">
                        The selected traffic sign image
                        will appear here.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    if image_file is None:
        st.info("Select or capture an image to begin recognition.")
        return

    st.divider()
    st.markdown("### Recognition")
    st.caption(f"Selected model: {selected_model}")

    if st.button(
        "Recognize Traffic Sign",
        type="primary",
        use_container_width=True,
        key="recognize_button",
    ):
        try:
            with st.spinner(
                f"Analysing with {selected_model}..."
            ):
                results = run_single_prediction(
                    selected_model,
                    image_file,
                )

            st.success("Recognition completed.")
            st.divider()

            render_prediction_result(
                results=results,
                model_name=selected_model,
            )

            st.caption(
                "Confidence represents the selected model's "
                "estimated probability for its prediction. "
                "It is not a guarantee of correctness."
            )

        except Exception as error:
            logger.exception("Recognition failed.")
            st.error("Traffic sign recognition failed.")
            st.exception(error)


# ============================================================
# MODEL COMPARISON SECTION
# ============================================================

def render_model_comparison_section(available_models):

    st.markdown("## Model Comparison")

    st.caption(
        "Evaluate the same image using each available "
        "trained model and compare their predictions."
    )

    image_file = st.session_state.get(
        "traffic_sign_image"
    )

    if image_file is None:
        st.info(
            "Upload or capture an image in the Recognition "
            "section before comparing models."
        )
        return

    try:
        preview = load_image(image_file)

        st.image(
            preview,
            caption="Image used for comparison",
            width=260,
        )

    except Exception as error:
        st.error("Unable to read the selected image.")
        st.exception(error)
        return

    if st.button(
        "Compare All Available Models",
        type="primary",
        use_container_width=True,
        key="compare_models_button",
    ):
        with st.spinner(
            "Running predictions across available models..."
        ):
            results = run_model_comparison(
                image_file,
                available_models,
            )

        st.session_state["model_comparison_results"] = results

    previous_results = st.session_state.get(
        "model_comparison_results"
    )

    if previous_results:
        st.divider()
        render_comparison_results(previous_results)


# ============================================================
# ABOUT SECTION
# ============================================================

def render_about_section():

    st.markdown("## About the Project")

    st.markdown(
        """
        <div class="about-intro">
            <div class="about-kicker">FINAL YEAR PROJECT</div>
            <div class="about-heading">
                An Improved Traffic Sign Recognition
            </div>
            <p class="about-lead">
                A deep learning-based application designed to
                recognise and classify traffic signs from
                user-provided images using trained convolutional
                neural network models.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("### Project Overview")

    st.write(APP_DESCRIPTION)

    st.markdown(
        """
        The application brings together image acquisition,
        image preprocessing, model inference and prediction
        presentation in one interface. Users can provide an
        image through file upload or camera capture, select a
        trained model, and view the resulting traffic sign
        classification.
        """
    )

    st.divider()

    st.markdown("### Recognition Workflow")

    workflow = [
        (
            "01",
            "Image acquisition",
            "Provide a traffic sign image through upload or camera capture.",
        ),
        (
            "02",
            "Image preprocessing",
            "Prepare the image using the input resolution and preprocessing method required by the selected model.",
        ),
        (
            "03",
            "Model inference",
            "Pass the processed image through the selected trained deep learning model.",
        ),
        (
            "04",
            "Prediction output",
            "Display the predicted traffic sign class and its confidence information.",
        ),
        (
            "05",
            "Model comparison",
            "Run the same image through available models and compare their predictions.",
        ),
    ]

    for number, heading, description in workflow:
        st.markdown(
            f"""
            <div class="workflow-row">
                <div class="workflow-number">{number}</div>
                <div class="workflow-content">
                    <div class="workflow-title">{heading}</div>
                    <div class="workflow-description">
                        {description}
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.divider()

    st.markdown("### Deep Learning Models")

    st.write(
        """
        The application provides access to the trained model
        architectures listed below. Each model uses its own
        configured input resolution and preprocessing method.
        """
    )

    model_columns = st.columns(2)

    model_items = list(MODEL_CONFIGS.items())

    for index, (model_name, config) in enumerate(model_items):

        with model_columns[index % 2]:

            width, height = config["image_size"]

            st.markdown(
                f"""
                <div class="model-info-card">
                    <div class="model-info-name">
                        {model_name}
                    </div>
                    <div class="model-info-detail">
                        Input size: {width} × {height}
                    </div>
                    <div class="model-info-detail">
                        Preprocessing: {config["preprocessing"]}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.divider()

    st.markdown("### Application Features")

    feature_columns = st.columns(2)

    features = [
        (
            "Image upload",
            "Accepts supported image formats for recognition.",
        ),
        (
            "Camera capture",
            "Captures traffic sign images through a compatible device camera.",
        ),
        (
            "Model selection",
            "Allows users to select from the trained models available in the project.",
        ),
        (
            "Prediction confidence",
            "Presents the confidence associated with the model's prediction.",
        ),
        (
            "Top predictions",
            "Displays alternative high-ranking predictions when provided by the model output.",
        ),
        (
            "Model comparison",
            "Compares predictions from the available models using the same input image.",
        ),
    ]

    for index, (heading, description) in enumerate(features):

        with feature_columns[index % 2]:
            st.markdown(
                f"""
                <div class="feature-info">
                    <div class="feature-info-title">
                        {heading}
                    </div>
                    <div class="feature-info-description">
                        {description}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.divider()

    st.markdown("### Important Information")

    st.markdown(
        """
        - Prediction confidence is not the same as validation accuracy.
        - Results depend on image quality, lighting, sign visibility,
          image orientation and the model's learned features.
        - Model comparison reports inference predictions for the
          selected image; it does not perform a new model evaluation
          against a labelled test dataset.
        """
    )

    st.markdown(
        """
        <div class="about-footer">
            <div class="about-footer-title">
                Traffic Sign Recognition
            </div>
            <div class="about-footer-text">
                An Improved Traffic Sign Recognition System
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ============================================================
# MAIN
# ============================================================

def main():

    load_css()
    render_dashboard_header()

    selected_model, available_models = render_model_selection()

    if selected_model is None:
        st.error(
            "No trained models are currently available. "
            "Check your model directories."
        )
        st.stop()

    active_section = render_navigation()

    st.divider()

    if active_section == "Recognition":
        render_recognition_section(selected_model)

    elif active_section == "Model Comparison":
        render_model_comparison_section(available_models)

    elif active_section == "About":
        render_about_section()


if __name__ == "__main__":
    main()
