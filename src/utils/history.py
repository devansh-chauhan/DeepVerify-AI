
import hashlib
from datetime import datetime

import streamlit as st


def file_fingerprint(file_bytes):
    """Generate a unique identifier for uploaded file content."""
    return hashlib.sha256(file_bytes).hexdigest()


def record_detection(
    file_id,
    file_name,
    media_type,
    prediction,
    confidence
):
    """Save a detection result once per uploaded file."""

    if "detection_history" not in st.session_state:
        st.session_state["detection_history"] = []

    history = st.session_state["detection_history"]

    # Prevent duplicate entries on Streamlit reruns.
    if any(item["id"] == file_id for item in history):
        return False

    record = {
        "id": file_id,
        "file_name": file_name,
        "media_type": media_type,
        "prediction": prediction,
        "confidence": round(float(confidence), 2),
        "timestamp": datetime.now().astimezone().strftime(
            "%d %b %Y, %I:%M:%S %p"
        )
    }

    history.insert(0, record)

    return True
