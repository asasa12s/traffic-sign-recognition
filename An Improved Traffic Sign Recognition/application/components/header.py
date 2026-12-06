
"""
Application Header
------------------
Displays the title and introduction of the application.
"""

import streamlit as st

from config.settings import (
    APP_TITLE,
    APP_DESCRIPTION,
)


def render_header():
    """Display the application header."""

    st.title(APP_TITLE)

    st.markdown(
        APP_DESCRIPTION
    )

    st.divider()
