import sys
from pathlib import Path
from PIL import Image
import streamlit as st

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from config import (
    BEST_MODEL_PATH,
    DEVICE,
    GPU_NAME,
    CUDA_AVAILABLE,
    DETECTION_THRESHOLD
)
from src.inference.image_inference import get_image_predictor

st.set_page_config(
    page_title="Image Analyser | DeepVerify AI",
    page_icon="🖼️",
    layout="wide"
)
from src.utils.history import record_detection, file_fingerprint

# Shared styling
st.markdown("""
<style>
    .main { background-color: #0b1120; }
    .hero {
        padding: 24px;
        border-radius: 14px;
        background: linear-gradient(120deg, #14213d, #1e3a5f);
        border: 1px solid #29466c;
        margin-bottom: 20px;
    }
    .hero h2 { color: #ffffff; margin-bottom: 6px; }
    .hero p { color: #cbd5e1; font-size: 15px; margin: 0; }
    .card {
        background: #111c30;
        border: 1px solid #263752;
        padding: 20px;
        border-radius: 12px;
        margin-bottom: 16px;
    }
    .result-badge-fake {
        display: inline-block;
        padding: 8px 16px;
        background-color: rgba(239, 68, 68, 0.2);
        color: #ef4444;
        border: 1px solid #ef4444;
        border-radius: 8px;
        font-weight: 700;
        font-size: 18px;
    }
    .result-badge-real {
        display: inline-block;
        padding: 8px 16px;
        background-color: rgba(34, 197, 94, 0.2);
        color: #22c55e;
        border: 1px solid #22c55e;
        border-radius: 8px;
        font-weight: 700;
        font-size: 18px;
    }
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
    <h2>🖼️ Image Authenticity Analyser</h2>
    <p>Analyze images for AI generation or synthetic manipulation using trained deep neural network models.</p>
</div>
""", unsafe_allow_html=True)

# Check model availability
model_available = BEST_MODEL_PATH.exists()
predictor = get_image_predictor(BEST_MODEL_PATH)

if not model_available:
    st.warning(
        f"⚠️ **Trained Image Model Checkpoint Not Found** at `{BEST_MODEL_PATH}`.\n\n"
        "To train the model, run the training pipeline via PowerShell:\n"
        "```powershell\n"
        ".\\.venv\\Scripts\\python.exe -m src.training.train_image --epochs 10\n"
        "```"
    )

col_upload, col_result = st.columns([1, 1], gap="large")

with col_upload:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("Upload Image")
    uploaded_file = st.file_uploader(
        "Choose an image (JPG, PNG, WEBP)",
        type=["jpg", "jpeg", "png", "webp"],
        help="Upload an image to test whether it is authentic or AI-generated."
    )
    st.markdown('</div>', unsafe_allow_html=True)

    if uploaded_file is not None:
        try:
            image = Image.open(uploaded_file)
            st.image(image, caption=f"Uploaded: {uploaded_file.name} ({image.size[0]}×{image.size[1]})", use_container_width=True)
        except Exception as e:
            st.error(f"Error opening image: {e}")
            image = None
    else:
        image = None

with col_result:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("Analysis Results")

    if uploaded_file is not None and image is not None:
        if not model_available:
            st.info("Analysis unavailable until model checkpoint is trained.")
        else:
            with st.spinner("Analyzing image authenticity..."):
                result = predictor.predict(image, threshold=DETECTION_THRESHOLD)

            if result.get("success"):
                is_fake = result["is_ai_generated"]
                conf = result["confidence"] * 100
                latency = result["latency_ms"]
                prob_real = result["probabilities"]["REAL"] * 100
                prob_fake = result["probabilities"]["FAKE"] * 100
                record_detection(
                    file_id=file_fingerprint(uploaded_file.getvalue()),
                    file_name=uploaded_file.name,
                    media_type="Image",
                    prediction="FAKE" if is_fake else "REAL",
                    confidence=conf
                )
                if is_fake:
                    st.markdown('<div class="result-badge-fake">🚨 AI-GENERATED / MANIPULATED</div>', unsafe_allow_html=True)
                else:
                    st.markdown('<div class="result-badge-real">✅ AUTHENTIC / REAL</div>', unsafe_allow_html=True)

                st.write("")
                st.metric("Confidence", f"{conf:.2f}%", help="Model prediction confidence")
                st.caption(f"Inference latency: {latency:.1f} ms | Device: {DEVICE}")

                st.divider()
                st.markdown("**Probability Breakdown:**")
                st.write(f"Authentic (REAL): {prob_real:.2f}%")
                st.progress(prob_real / 100.0)

                st.write(f"AI-Generated (FAKE): {prob_fake:.2f}%")
                st.progress(prob_fake / 100.0)
            else:
                st.error(f"Inference error: {result.get('error')}")
    else:
        st.write("Upload an image on the left to begin analysis.")

    st.markdown('</div>', unsafe_allow_html=True)
