
import tempfile
import time
from pathlib import Path

import streamlit as st

from src.inference.video_inference import get_video_predictor


st.set_page_config(
    page_title="Video Analyser | DeepVerify AI",
    page_icon="🎬",
    layout="wide"
)
from src.utils.history import record_detection, file_fingerprint

st.title("Video Analyser")
st.caption("AI-generated and manipulated video detection")

st.info(
    "Upload a video to analyse eight representative frames "
    "using the trained UADFV EfficientNet-B0 model."
)

uploaded_file = st.file_uploader(
    "Upload a video",
    type=["mp4", "avi", "mov", "mkv"],
    help="Supported formats: MP4, AVI, MOV and MKV."
)

if uploaded_file is not None:

    file_size_mb = uploaded_file.size / (1024 * 1024)

    st.write(
        f"**File:** {uploaded_file.name}  |  "
        f"**Size:** {file_size_mb:.2f} MB"
    )

    st.video(uploaded_file)

    if st.button(
        "Analyse Video",
        type="primary",
        use_container_width=True
    ):

        temp_path = None

        try:
            suffix = Path(uploaded_file.name).suffix or ".mp4"

            with tempfile.NamedTemporaryFile(
                delete=False,
                suffix=suffix
            ) as temp_file:
                temp_file.write(uploaded_file.getbuffer())
                temp_path = temp_file.name

            with st.spinner("Analysing video frames..."):

                predictor = get_video_predictor()
                result = predictor.predict(temp_path)

            if not result["success"]:
                st.error(
                    f"Video analysis failed: {result['error']}"
                )

            else:
                st.divider()
                st.subheader("Analysis Results")

                prediction = result["prediction"]
                confidence = result["confidence"]
                
                record_detection(
    	      	    file_id=file_fingerprint(uploaded_file.getvalue()),
          		    file_name=uploaded_file.name,
          		    media_type="Video",
          		    prediction=prediction,
          		    confidence=confidence
 		        )

                if prediction == "FAKE":
                    st.error(
                        f"FAKE VIDEO DETECTED — "
                        f"{confidence:.2f}% confidence"
                    )
                else:
                    st.success(
                        f"REAL VIDEO — "
                        f"{confidence:.2f}% confidence"
                    )

                col1, col2, col3 = st.columns(3)

                col1.metric(
                    "Prediction",
                    prediction
                )

                col2.metric(
                    "Confidence",
                    f"{confidence:.2f}%"
                )

                col3.metric(
                    "Processing Time",
                    f"{result['latency_ms']:.2f} ms"
                )

                st.divider()
                st.subheader("Class Probabilities")

                prob1, prob2 = st.columns(2)

                prob1.metric(
                    "REAL Probability",
                    f"{result['probabilities']['REAL']:.2f}%"
                )

                prob2.metric(
                    "FAKE Probability",
                    f"{result['probabilities']['FAKE']:.2f}%"
                )

                st.progress(
                    result["probabilities"]["FAKE"] / 100,
                    text="FAKE probability"
                )

                st.divider()
                st.subheader("Frame-Level Analysis")

                st.caption(
                    "FAKE probability for each of the "
                    "eight sampled frames."
                )

                for index, probability in enumerate(
                    result["frame_probabilities"],
                    start=1
                ):
                    st.write(
                        f"Frame {index}: {probability:.2f}%"
                    )
                    st.progress(probability / 100)

                st.caption(
                    f"Total frames analysed: "
                    f"{result['frames_analyzed']}"
                )

                st.warning(
                    "DeepVerify AI provides a probabilistic "
                    "assessment, not definitive proof of "
                    "authenticity or manipulation."
                )

        except Exception as exc:
            st.error(f"Analysis error: {exc}")

        finally:
            if temp_path and Path(temp_path).exists():
                Path(temp_path).unlink()

else:
    st.info("Upload a video to begin analysis.")
