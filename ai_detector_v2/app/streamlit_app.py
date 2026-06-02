import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import streamlit as st
from PIL import Image
import io

from api.model_cache import predict_bytes

# ── Page Config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AI Image and Video Detector",
    page_icon="🕵️",
    layout="centered",
    initial_sidebar_state="collapsed",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap');

* { font-family: 'Inter', sans-serif; }

.main { background: #0f0f17; }

.stApp { background: linear-gradient(135deg, #0f0f17 0%, #1a1a2e 100%); }

.result-card {
    border-radius: 16px;
    padding: 2rem;
    text-align: center;
    margin: 1rem 0;
    animation: fadeIn 0.5s ease;
}
.result-real {
    background: linear-gradient(135deg, #0d4f3c, #1a7a5e);
    border: 2px solid #22c55e;
}
.result-fake {
    background: linear-gradient(135deg, #4f0d0d, #7a1a1a);
    border: 2px solid #ef4444;
}
.result-label {
    font-size: 2.5rem;
    font-weight: 700;
    margin-bottom: 0.5rem;
}
.confidence-text {
    font-size: 1.2rem;
    opacity: 0.85;
}
.metric-box {
    background: rgba(255,255,255,0.05);
    border-radius: 12px;
    padding: 1rem;
    text-align: center;
}
@keyframes fadeIn {
    from { opacity: 0; transform: translateY(10px); }
    to   { opacity: 1; transform: translateY(0); }
}
</style>
""", unsafe_allow_html=True)

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown("""
<div style='text-align:center; padding: 2rem 0 1rem;'>
    <h1 style='font-size:2.8rem; font-weight:700; color:#e2e8f0;'>
        🕵️ AI Image Detector!
    </h1>
    <p style='color:#94a3b8; font-size:1.1rem;'>
        Powered by EfficientNet-B3 · Upload a face image to detect if it's REAL or AI-generated
    </p>
</div>
""", unsafe_allow_html=True)

st.divider()

# ── Upload ────────────────────────────────────────────────────────────────────
uploaded = st.file_uploader(
    "Drop an image here or click to browse",
    type=["jpg", "jpeg", "png", "webp"],
    label_visibility="visible",
)

if uploaded:
    col1, col2 = st.columns([1, 1], gap="large")

    with col1:
        img = Image.open(uploaded).convert("RGB")
        st.image(img, caption="Uploaded Image", use_container_width=True)

    with col2:
        with st.spinner("🔍 Analyzing..."):
            img_bytes = uploaded.getvalue()
            try:
                result = predict_bytes(img_bytes)
            except FileNotFoundError:
                st.error("⚠️ Model checkpoint not found. Please train the model first:\n\n`python src/models/train.py`")
                st.stop()
            except Exception as e:
                st.error(f"Inference error: {e}")
                st.stop()

        label      = result["label"]
        confidence = result["confidence"]
        probs      = result["probabilities"]
        ms         = result["processing_ms"]

        is_real    = label == "REAL"
        card_class = "result-real" if is_real else "result-fake"
        emoji      = "✅" if is_real else "❌"
        color      = "#22c55e" if is_real else "#ef4444"

        st.markdown(f"""
        <div class='result-card {card_class}'>
            <div class='result-label' style='color:{color};'>{emoji} {label}</div>
            <div class='confidence-text' style='color:#e2e8f0;'>
                Confidence: <strong>{confidence:.1f}%</strong>
            </div>
        </div>
        """, unsafe_allow_html=True)

        # Confidence bars
        st.markdown("##### Class Probabilities")
        for cls, prob in probs.items():
            bar_color = "#22c55e" if cls == "REAL" else "#ef4444"
            st.markdown(f"**{cls}**")
            st.progress(int(prob), text=f"{prob:.1f}%")

        # Metrics
        st.markdown(f"""
        <div class='metric-box' style='margin-top:1rem;'>
            <span style='color:#94a3b8; font-size:0.85rem;'>⚡ Processing time</span><br>
            <span style='color:#e2e8f0; font-size:1.1rem; font-weight:600;'>{ms} ms</span>
        </div>
        """, unsafe_allow_html=True)

else:
    st.markdown("""
    <div style='text-align:center; color:#475569; padding: 3rem 0;'>
        <div style='font-size:4rem;'>📸</div>
        <div style='font-size:1rem; margin-top:0.5rem;'>Upload a face image to get started</div>
    </div>
    """, unsafe_allow_html=True)

# ── Footer ────────────────────────────────────────────────────────────────────
st.divider()
st.markdown("""
<div style='text-align:center; color:#475569; font-size:0.8rem;'>
    AI Detect Pro v2.0 · EfficientNet-B3 · Built for M5 Mac
</div>
""", unsafe_allow_html=True)
