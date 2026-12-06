
"""
Prediction Result Component
---------------------------
Displays the predicted traffic sign and confidence scores.
"""

import streamlit as st


def render_prediction_result(results, model_name):
    """
    Display the traffic sign prediction results.

    Args:
        results: Dictionary returned by predict_image().
        model_name: Name of the model used for prediction.
    """

    if not results:
        st.warning("No prediction results are available.")
        return

    st.subheader("Prediction Results")

    st.caption(f"Model used: {model_name}")

    # Main prediction
    st.markdown("### Recognised Traffic Sign")

    st.success(
        f"**{results['class_name']}**"
    )

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            label="Predicted Class ID",
            value=results["class_id"],
        )

    with col2:
        st.metric(
            label="Confidence",
            value=f"{results['confidence_percent']:.2f}%",
        )

    # Top predictions
    st.markdown("### Top Predictions")

    for index, prediction in enumerate(
        results["top_predictions"],
        start=1,
    ):

        st.markdown(
            f"**{index}. {prediction['class_name']}** "
            f"— {prediction['confidence_percent']:.2f}%"
        )

        st.progress(
            min(
                max(prediction["confidence"], 0.0),
                1.0,
            )
        )
