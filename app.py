
import sys
from pathlib import Path

import streamlit as st

# ==========================================
# PROJECT CONFIGURATION
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from config import (
    PROJECT_NAME,
    DEVICE,
    GPU_NAME,
    CUDA_AVAILABLE,
    MODELS_DIR,
    BEST_MODEL_PATH,
    IMAGE_SIZE,
)

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="DeepVerify AI",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# MODEL STATUS
# ==========================================

efficientnet_available = BEST_MODEL_PATH.exists()

video_model_available = (
    MODELS_DIR / "uadfv_video_best.pth"
).exists()

# ==========================================
# CUSTOM STYLING
# ==========================================

st.markdown("""
<style>
    .main {
        background-color: #0b1120;
    }

    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }

    .hero {
        padding: 28px;
        border-radius: 16px;
        background: linear-gradient(120deg, #14213d, #1e3a5f);
        border: 1px solid #29466c;
        margin-bottom: 24px;
    }

    .hero h1 {
        color: #ffffff;
        font-size: 38px;
        margin-bottom: 8px;
    }

    .hero p {
        color: #cbd5e1;
        font-size: 16px;
    }

    .metric-card {
        background: #111c30;
        border: 1px solid #263752;
        padding: 20px;
        border-radius: 12px;
        min-height: 120px;
    }

    .metric-label {
        color: #94a3b8;
        font-size: 14px;
    }

    .metric-value {
        color: #f8fafc;
        font-size: 23px;
        font-weight: 700;
        margin-top: 8px;
    }

    .section-title {
        color: #f1f5f9;
        font-size: 22px;
        font-weight: 650;
        margin-top: 25px;
        margin-bottom: 12px;
    }

    .info-card {
        background: #111c30;
        border: 1px solid #263752;
        padding: 18px;
        border-radius: 12px;
        margin-bottom: 12px;
    }

    .info-card h4 {
        color: #e2e8f0;
        margin-bottom: 8px;
    }

    .info-card p {
        color: #94a3b8;
        font-size: 14px;
    }

    footer {
        visibility: hidden;
    }
</style>
""", unsafe_allow_html=True)

# ==========================================
# SIDEBAR NAVIGATION
# ==========================================

with st.sidebar:

    st.markdown("## 🔍 DeepVerify AI")
    st.caption("AI-powered media authenticity research")

    st.divider()

    st.markdown("### Navigation")

    st.page_link(
        "app.py",
        label="Dashboard",
        icon="🏠"
    )

    st.page_link(
        "pages/1_Image_Analyser.py",
        label="Image Analyser",
        icon="🖼️"
    )

    st.page_link(
        "pages/2_Video_Analyser.py",
        label="Video Analyser",
        icon="🎬"
    )

    st.page_link(
        "pages/3_Model_Evaluation.py",
        label="Model Evaluation",
        icon="📊"
    )

    st.page_link(
        "pages/4_History.py",
        label="Analysis History",
        icon="📁"
    )

    st.page_link(
        "pages/5_Labs.py",
        label="Research Labs",
        icon="🧪"
    )

    st.page_link(
        "pages/6_About.py",
        label="About Project",
        icon="ℹ️"
    )

    st.divider()

    st.caption("SYSTEM INFORMATION")

    st.write(f"Device: `{DEVICE}`")

    st.write(
        f"Image size: `{IMAGE_SIZE} × {IMAGE_SIZE}`"
    )

    if CUDA_AVAILABLE:
        st.success(f"GPU available: {GPU_NAME}")
    else:
        st.warning("CUDA unavailable. CPU mode active.")

# ==========================================
# MAIN DASHBOARD
# ==========================================

st.markdown(f"""
<div class="hero">
    <h1>{PROJECT_NAME}</h1>
    <p>
        Multimodal research framework for detecting
        manipulated and AI-generated visual content.
    </p>
</div>
""", unsafe_allow_html=True)

# ==========================================
# SYSTEM OVERVIEW
# ==========================================

st.markdown(
    '<div class="section-title">System Overview</div>',
    unsafe_allow_html=True
)

col1, col2, col3, col4 = st.columns(4)

with col1:

    st.markdown("""
    <div class="metric-card">
        <div class="metric-label">Compute Device</div>
        <div class="metric-value">GPU / CPU</div>
    </div>
    """, unsafe_allow_html=True)

    st.caption(
        GPU_NAME if CUDA_AVAILABLE else "CPU mode"
    )

with col2:

    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">Image Detection Model</div>
        <div class="metric-value">
            {"Available" if efficientnet_available else "Unavailable"}
        </div>
    </div>
    """, unsafe_allow_html=True)

with col3:

    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">Video Detection Model</div>
        <div class="metric-value">
            {"Available" if video_model_available else "Unavailable"}
        </div>
    </div>
    """, unsafe_allow_html=True)

with col4:

    st.markdown("""
    <div class="metric-card">
        <div class="metric-label">Input Resolution</div>
        <div class="metric-value">224 × 224</div>
    </div>
    """, unsafe_allow_html=True)

# ==========================================
# PROJECT MODULES
# ==========================================

st.markdown(
    '<div class="section-title">Project Modules</div>',
    unsafe_allow_html=True
)

col1, col2 = st.columns(2)

with col1:

    st.markdown("""
    <div class="info-card">
        <h4>Image Authenticity Analysis</h4>
        <p>
            Analyse uploaded images using a trained
            EfficientNet-B0 deep learning model.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="info-card">
        <h4>Video Frame Analysis</h4>
        <p>
            Analyse eight representative video frames
            and aggregate their prediction probabilities.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="info-card">
        <h4>Detection History</h4>
        <p>
            Review previous image and video predictions,
            confidence scores and timestamps.
        </p>
    </div>
    """, unsafe_allow_html=True)

with col2:

    st.markdown("""
    <div class="info-card">
        <h4>Model Evaluation</h4>
        <p>
            Review accuracy, precision, recall,
            F1-score, ROC-AUC and confusion matrices.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="info-card">
        <h4>Robustness Analysis</h4>
        <p>
            Examine image model performance under
            different image distortions and transformations.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="info-card">
        <h4>Research Labs</h4>
        <p>
            Experimental workspace for future research
            and additional detection capabilities.
        </p>
    </div>
    """, unsafe_allow_html=True)

# ==========================================
# DEVELOPMENT STATUS
# ==========================================

st.markdown(
    '<div class="section-title">Development Status</div>',
    unsafe_allow_html=True
)

if efficientnet_available and video_model_available:

    st.success(
        "Image and video detection models are available."
    )

elif efficientnet_available:

    st.warning(
        "Image detection is available; "
        "video model is unavailable."
    )

elif video_model_available:

    st.warning(
        "Video detection is available; "
        "image model is unavailable."
    )

else:

    st.error(
        "No trained detection checkpoints are available."
    )

# ==========================================
# DISCLAIMER
# ==========================================

st.caption(
    "DeepVerify AI is a research prototype. "
    "Its outputs are probabilistic model assessments, "
    "not definitive forensic conclusions."
)

st.divider()

st.markdown(
    "<center>DeepVerify AI | Research & Development</center>",
    unsafe_allow_html=True
)
