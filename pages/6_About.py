import streamlit as st

st.set_page_config(
    page_title="About | DeepVerify AI",
    page_icon="ℹ️",
    layout="wide"
)

st.title("About DeepVerify AI")

st.markdown(
    """
    ### Multimodal Deepfake and AI-Generated Content Detection

    DeepVerify AI is an AI-powered application designed to analyse
    digital images and videos and identify potential manipulation
    or AI-generated content.

    The platform provides separate image and video analysis modules,
    supported by trained deep learning models.
    """
)

st.divider()

st.subheader("Project Objectives")

st.markdown(
    """
    - Detect potentially manipulated or AI-generated images.
    - Analyse videos using representative sampled frames.
    - Present prediction confidence and class probabilities.
    - Maintain a history of previous detection results.
    - Provide model evaluation metrics and visualisations.
    """
)

st.divider()

st.subheader("Technology Stack")

col1, col2 = st.columns(2)

with col1:
    st.markdown(
        """
        **Programming and Frameworks**
        - Python
        - Streamlit
        - PyTorch
        - OpenCV
        - Pillow
        - NumPy
        - Pandas
        - Scikit-learn
        """
    )

with col2:
    st.markdown(
        """
        **Deep Learning**
        - EfficientNet-B0
        - Convolutional Neural Networks
        - Transfer Learning
        - Frame-level video analysis
        - Probability-based prediction
        """
    )

st.divider()

st.subheader("Detection Models")

col1, col2 = st.columns(2)

with col1:
    st.markdown("**Image Detection**")
    st.write("Architecture: EfficientNet-B0")
    st.write("Checkpoint: `efficientnet_best.pth`")
    st.write("Evaluated test samples: 20,000")
    st.metric("Test Accuracy", "98.545%")
    st.metric("ROC-AUC", "99.90%")

with col2:
    st.markdown("**Video Detection**")
    st.write("Architecture: EfficientNet-B0")
    st.write("Checkpoint: `uadfv_video_best.pth`")
    st.write("Dataset: UADFV")
    st.write("Video analysis: 8 sampled frames")
    st.metric("Test Accuracy", "100%")
    st.caption("Evaluated on 16 held-out test videos only.")

st.divider()

st.subheader("Development Team")

st.markdown(
    """
    **Project:** DeepVerify AI

    **Team Members:**
    - Devansh Chauhan
    - Mohd. Abid
    - Anmol Pal

    **Branch:** AIML 3B1

    **Project Guide:** Mr. Abhishek Sengar
    """
)

st.divider()

st.subheader("Important Disclaimer")

st.warning(
    """
    DeepVerify AI provides probabilistic predictions, not definitive
    proof of authenticity or manipulation.

    Model performance on a particular test dataset does not guarantee
    the same performance on unseen real-world content. Predictions
    may be incorrect, especially for unfamiliar manipulation methods,
    compression, low-quality media or out-of-distribution inputs.
    """
)

st.caption("DeepVerify AI | Academic Project")