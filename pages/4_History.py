import streamlit as st
import pandas as pd

st.set_page_config(
    page_title="History | DeepVerify AI",
    page_icon="📋",
    layout="wide"
)

st.title("Detection History")
st.caption("Review your recent image and video analysis results.")

history = st.session_state.get("detection_history", [])

if not history:
    st.info(
        "No detection history yet. Analyse an image or video "
        "to see your results here."
    )

else:
    total = len(history)
    fake_count = sum(item["prediction"] == "FAKE" for item in history)
    real_count = sum(item["prediction"] == "REAL" for item in history)

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Analyses", total)
    col2.metric("FAKE Detected", fake_count)
    col3.metric("REAL Detected", real_count)

    st.divider()
    st.subheader("Recent Analyses")

    df = pd.DataFrame(history)

    df = df.rename(columns={
        "file_name": "File Name",
        "media_type": "Media Type",
        "prediction": "Prediction",
        "confidence": "Confidence (%)",
        "timestamp": "Date & Time"
    })

    st.dataframe(
        df[
            [
                "File Name",
                "Media Type",
                "Prediction",
                "Confidence (%)",
                "Date & Time"
            ]
        ],
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    if st.button("Clear History", type="secondary"):
        st.session_state["detection_history"] = []
        st.rerun()

    st.caption(
        "History is stored in the current Streamlit session. "
        "It will not persist after the session ends or the app restarts."
    )