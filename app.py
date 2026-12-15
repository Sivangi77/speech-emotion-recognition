import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
import torch

from audio_utils import LABELS, SAMPLE_RATE, load_logmel_from_bytes
from models import EmotionCNN, EmotionCRNN

st.set_page_config(page_title="Speech Emotion Recognition", layout="centered")

MODEL_DIR = Path("models")


@st.cache_resource
def load_models() -> dict:
    loaded = {}
    configs = [
        ("CRNN (CNN + BiGRU)", "crnn_best.pt", EmotionCRNN),
        ("2D CNN", "cnn_best.pt", EmotionCNN),
    ]
    for label, filename, cls in configs:
        ckpt = MODEL_DIR / filename
        if ckpt.exists():
            model = cls(num_classes=len(LABELS))
            model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
            model.eval()
            loaded[label] = model
    return loaded


def plot_audio(audio: np.ndarray, sr: int, logmel: np.ndarray):
    fig, axes = plt.subplots(2, 1, figsize=(8, 4.5))
    times = np.arange(len(audio)) / sr
    axes[0].plot(times, audio, linewidth=0.6, color="#2563eb")
    axes[0].set_title("Waveform")
    axes[0].set_xlabel("Time (s)")
    axes[0].set_ylabel("Amplitude")

    img = axes[1].imshow(logmel, aspect="auto", origin="lower", cmap="magma")
    axes[1].set_title("Log-Mel Spectrogram (64 bands, 16 kHz)")
    axes[1].set_xlabel("Frame")
    axes[1].set_ylabel("Mel bin")
    fig.colorbar(img, ax=axes[1], fraction=0.025, pad=0.02)
    plt.tight_layout()
    return fig


st.title("Speech Emotion Recognition")
st.write("Upload a short `.wav` speech clip to classify vocal expression across 6 categories.")
st.info(
    "Scope note: Trained on acted benchmark speech (RAVDESS). Predictions reflect vocal "
    "expression categories rather than a speaker's true internal feelings."
)

models = load_models()
if not models:
    st.error("No saved models found in `models/`. Run `python train.py` first.")
    st.stop()

model_name = st.selectbox("Model", list(models.keys()))
uploaded = st.file_uploader("Upload speech recording (.wav)", type=["wav"])

if uploaded is not None:
    raw_bytes = uploaded.read()
    st.audio(raw_bytes, format="audio/wav")

    try:
        audio, sr, logmel = load_logmel_from_bytes(raw_bytes)
    except Exception as exc:
        st.error(f"Could not read audio file: {exc}")
        st.stop()

    if st.button("Predict emotion", type="primary", use_container_width=True):
        x = torch.tensor(logmel).unsqueeze(0).unsqueeze(0)  # (1, 1, 64, 251)
        with torch.no_grad():
            probs = torch.softmax(models[model_name](x), dim=1).squeeze(0).numpy()

        top_idx = int(np.argmax(probs))
        st.subheader(f"Predicted emotion: {LABELS[top_idx]}")
        st.metric("Confidence", f"{probs[top_idx]:.1%}")

        prob_df = pd.DataFrame({"Probability": probs}, index=LABELS).sort_values(
            "Probability", ascending=False
        )
        st.bar_chart(prob_df)
        st.pyplot(plot_audio(audio, sr, logmel))

metrics_path = MODEL_DIR / "metrics.json"
if metrics_path.exists():
    st.divider()
    st.subheader("Held-out test set metrics (speaker-disjoint)")
    st.json(json.loads(metrics_path.read_text())["results"])