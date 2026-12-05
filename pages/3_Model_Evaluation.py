import sys
import json
from pathlib import Path
import streamlit as st
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from config import (
    RESULTS_DIR,
    GRAPHS_DIR,
    CONFUSION_MATRIX_DIR,
    ROBUSTNESS_DIR,
    BEST_MODEL_PATH
)

st.set_page_config(
    page_title="Model Evaluation | DeepVerify AI",
    page_icon="📊",
    layout="wide"
)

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
    .metric-card {
        background: #111c30;
        border: 1px solid #263752;
        padding: 16px;
        border-radius: 10px;
    }
    .metric-label { color: #94a3b8; font-size: 13px; }
    .metric-val { color: #f8fafc; font-size: 22px; font-weight: 700; margin-top: 4px; }
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
    <h2>📊 Model Performance & Evaluation</h2>
    <p>Comprehensive evaluation metrics, confusion matrix, and ROC curves on the official untouched test set.</p>
</div>
""", unsafe_allow_html=True)

# Check for metrics
metrics_path = RESULTS_DIR / "metrics.json"
if not metrics_path.exists():
    metrics_path = RESULTS_DIR / "metrics_smoke.json"

if not metrics_path.exists():
    st.info(
        "No evaluation results found yet. After training your model, evaluate it using:\n\n"
        "```powershell\n"
        ".\\.venv\\Scripts\\python.exe -m src.training.evaluate_image\n"
        "```"
    )
else:
    with open(metrics_path, "r", encoding="utf-8") as f:
        metrics = json.load(f)

    is_smoke = "smoke" in metrics_path.name
    if is_smoke:
        st.warning("⚠️ Displaying SMOKE TEST evaluation metrics (quick subset run). Full test metrics will replace this after complete evaluation.")

    col1, col2, col3, col4, col5 = st.columns(5)
    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Test Accuracy</div>
            <div class="metric-val">{metrics.get('accuracy', 0)*100:.2f}%</div>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Precision</div>
            <div class="metric-val">{metrics.get('precision', 0)*100:.2f}%</div>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Recall</div>
            <div class="metric-val">{metrics.get('recall', 0)*100:.2f}%</div>
        </div>
        """, unsafe_allow_html=True)

    with col4:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">F1-Score</div>
            <div class="metric-val">{metrics.get('f1_score', 0):.4f}</div>
        </div>
        """, unsafe_allow_html=True)

    with col5:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">ROC AUC</div>
            <div class="metric-val">{metrics.get('roc_auc', 0):.4f}</div>
        </div>
        """, unsafe_allow_html=True)

    st.write("")
    st.caption(f"Evaluated on {metrics.get('test_samples', 0)} test samples.")

    st.divider()

    # Visualizations
    col_cm, col_roc = st.columns(2)

    cm_img = CONFUSION_MATRIX_DIR / ("confusion_matrix_smoke.png" if is_smoke else "confusion_matrix.png")
    roc_img = GRAPHS_DIR / ("roc_curve_smoke.png" if is_smoke else "roc_curve.png")
    hist_img = GRAPHS_DIR / "training_history.png"

    with col_cm:
        st.subheader("Confusion Matrix")
        if cm_img.exists():
            st.image(str(cm_img), use_container_width=True)
        else:
            st.write("Confusion matrix chart not available.")

    with col_roc:
        st.subheader("ROC Curve")
        if roc_img.exists():
            st.image(str(roc_img), use_container_width=True)
        else:
            st.write("ROC curve chart not available.")

    if hist_img.exists():
        st.divider()
        st.subheader("Training & Validation Curves")
        st.image(str(hist_img), use_container_width=True)

    # Classification report text
    report_file = RESULTS_DIR / ("classification_report_smoke.txt" if is_smoke else "classification_report.txt")
    if report_file.exists():
        st.divider()
        st.subheader("Detailed Classification Report")
        with open(report_file, "r", encoding="utf-8") as f:
            st.code(f.read(), language="text")

# ==========================================
# PHASE 2: IMAGE ROBUSTNESS TESTING
# ==========================================
st.divider()
st.header("🛡️ Phase 2: Image Robustness & Perturbation Testing")
st.caption(
    "Evaluation of model performance under real-world image distortions (JPEG compression, downscaling, "
    "blur, and noise). Clearly distinguishes baseline test performance from transformed-image robustness results."
)

rob_metrics_file = ROBUSTNESS_DIR / "robustness_metrics.json"
if not rob_metrics_file.exists():
    rob_metrics_file = ROBUSTNESS_DIR / "robustness_metrics_smoke.json"

if not rob_metrics_file.exists():
    st.info(
        "No robustness evaluation results found yet. Execute the robustness testing pipeline via PowerShell:\n\n"
        "```powershell\n"
        ".\\.venv\\Scripts\\python.exe -m src.training.robustness_image\n"
        "```"
    )
else:
    with open(rob_metrics_file, "r", encoding="utf-8") as f:
        rob_data = json.load(f)

    is_rob_smoke = rob_data.get("smoke_test", False)
    if is_rob_smoke:
        st.warning("⚠️ Displaying ROBUSTNESS SMOKE TEST results (100 samples). Full 20,000-image evaluation will replace this.")

    st.write(f"**Evaluation Date:** `{rob_data.get('evaluation_date', 'N/A')}` | **Samples Per Condition:** `{rob_data.get('test_images_per_condition', 20000)}`")

    # Robustness comparison summary table
    results_map = rob_data.get("results", {})
    baseline_acc = results_map.get("baseline", {}).get("accuracy", 1.0) * 100

    table_data = []
    for k, v in results_map.items():
        acc = v["accuracy"] * 100
        delta = acc - baseline_acc
        delta_str = f"{delta:+.2f}%" if k != "baseline" else "Baseline"
        table_data.append({
            "Perturbation Condition": v["display_name"],
            "Accuracy": f"{acc:.2f}%",
            "Precision": f"{v['precision']*100:.2f}%",
            "Recall": f"{v['recall']*100:.2f}%",
            "F1-Score": f"{v['f1_score']:.4f}",
            "ROC-AUC": f"{v['roc_auc']:.4f}",
            "Delta vs Baseline": delta_str
        })

    import pandas as pd
    df_robustness = pd.DataFrame(table_data)
    st.dataframe(df_robustness, use_container_width=True, hide_index=True)

    # Robustness Graphs
    st.subheader("Perturbation Degradation Analysis")

    summary_img = ROBUSTNESS_DIR / "robustness_summary.png"
    if summary_img.exists():
        st.image(str(summary_img), use_container_width=True, caption="Overall Model Performance across All Distortions")

    col_g1, col_g2 = st.columns(2)
    with col_g1:
        jpeg_img = ROBUSTNESS_DIR / "jpeg_robustness.png"
        if jpeg_img.exists():
            st.image(str(jpeg_img), use_container_width=True)

        blur_img = ROBUSTNESS_DIR / "blur_robustness.png"
        if blur_img.exists():
            st.image(str(blur_img), use_container_width=True)

    with col_g2:
        noise_img = ROBUSTNESS_DIR / "noise_robustness.png"
        if noise_img.exists():
            st.image(str(noise_img), use_container_width=True)

        resize_img = ROBUSTNESS_DIR / "resize_robustness.png"
        if resize_img.exists():
            st.image(str(resize_img), use_container_width=True)


# ==========================================
# PHASE 3: VIDEO DETECTION EVALUATION
# ==========================================

st.divider()
st.header("Video Detection Evaluation")
st.caption(
    "Held-out UADFV video test evaluation using the trained "
    "EfficientNet-B0 model and mean frame-level FAKE probability."
)

VIDEO_EVALUATION_DIR = (
    PROJECT_ROOT / "evaluation" / "video_test"
)

video_metrics_file = VIDEO_EVALUATION_DIR / "metrics.json"

if not video_metrics_file.exists():
    st.info(
        "Video evaluation results are not available yet. "
        "Run the video evaluation pipeline first."
    )
else:
    with open(video_metrics_file, "r", encoding="utf-8") as f:
        video_metrics = json.load(f)

    st.markdown("### Video Test Performance")

    st.caption(
        f"Dataset: {video_metrics.get('dataset', 'UADFV')} | "
        f"Split: {video_metrics.get('split', 'test').upper()} | "
        f"Checkpoint: {video_metrics.get('checkpoint', 'N/A')}"
    )

    vcol1, vcol2, vcol3, vcol4, vcol5 = st.columns(5)

    video_metric_items = [
        (vcol1, "Accuracy", "accuracy", True),
        (vcol2, "Precision", "precision", True),
        (vcol3, "Recall", "recall", True),
        (vcol4, "F1-Score", "f1_score", False),
        (vcol5, "ROC-AUC", "roc_auc", False),
    ]

    for col, label, key, percentage in video_metric_items:
        value = video_metrics.get(key, 0)

        if percentage:
            display_value = f"{value * 100:.2f}%"
        else:
            display_value = f"{value:.4f}"

        with col:
            st.metric(label, display_value)

    st.write("")

    info1, info2, info3 = st.columns(3)

    info1.metric(
        "Test Videos",
        video_metrics.get("test_videos", 0)
    )

    info2.metric(
        "REAL Videos",
        video_metrics.get("real_videos", 0)
    )

    info3.metric(
        "FAKE Videos",
        video_metrics.get("fake_videos", 0)
    )

    st.caption(
        f"Frames per video: {video_metrics.get('frames_per_video', 8)} | "
        f"Aggregation: {video_metrics.get('aggregation', 'N/A')} | "
        f"Threshold: {video_metrics.get('threshold', 0.5)}"
    )

    st.divider()

    video_cm, video_roc = st.columns(2)

    with video_cm:
        st.subheader("Video Confusion Matrix")

        video_cm_img = VIDEO_EVALUATION_DIR / "confusion_matrix.png"

        if video_cm_img.exists():
            st.image(
                str(video_cm_img),
                use_container_width=True
            )
        else:
            st.info("Video confusion matrix is unavailable.")

    with video_roc:
        st.subheader("Video ROC Curve")

        video_roc_img = VIDEO_EVALUATION_DIR / "roc_curve.png"

        if video_roc_img.exists():
            st.image(
                str(video_roc_img),
                use_container_width=True
            )
        else:
            st.info("Video ROC curve is unavailable.")

    video_report = (
        VIDEO_EVALUATION_DIR / "classification_report.txt"
    )

    if video_report.exists():
        st.divider()
        st.subheader("Video Classification Report")

        with open(video_report, "r", encoding="utf-8") as f:
            st.code(f.read(), language="text")

    st.caption(
        "Research limitation: These metrics represent the "
        "16-video UADFV held-out test split and should not be "
        "interpreted as a guarantee of performance on unseen "
        "datasets or real-world videos."
    )
