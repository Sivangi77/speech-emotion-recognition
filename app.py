import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
import torch

from audio_utils import LABELS, SAMPLE_RATE, load_audio_from_bytes
from models import EmotionCNN, EmotionCRNN

st.set_page_config(page_title="Speech Emotion Recognition", layout="centered")

MODEL_DIR = Path("models")


@st.cache_resource
def load_models() -> dict:
    loaded = {}
    torch_specs = [
        ("CRNN (Noise + SpecAugment)", "crnn_aug_best.pt", EmotionCRNN),
        ("CRNN (Clean)", "crnn_best.pt", EmotionCRNN),
        ("2D CNN (Clean)", "cnn_best.pt", EmotionCNN),
    ]
    for label, filename, cls in torch_specs:
        ckpt = MODEL_DIR / filename
        if ckpt.exists():
            model = cls(num_classes=len(LABELS))
            model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
            model.eval()
            loaded[label] = ("torch", model)

    svm_path = MODEL_DIR / "svm_baseline.joblib"
    if svm_path.exists():
        loaded["RBF-SVM Baseline (MFCC)"] = ("sklearn", joblib.load(svm_path))

    return loaded


def plot_audio_diagnostics(audio: np.ndarray, sr: int, logmel: np.ndarray):
    fig, axes = plt.subplots(2, 1, figsize=(8, 4.6))
    times = np.arange(len(audio)) / sr
    axes[0].plot(times, audio, linewidth=0.6, color="#2563eb")
    axes[0].set_title(f"Waveform ({len(audio) / sr:.2f}s @ {sr} Hz)")
    axes[0].set_xlabel("Time (s)")
    axes[0].set_ylabel("Amplitude")

    img = axes[1].imshow(logmel, aspect="auto", origin="lower", cmap="magma")
    axes[1].set_title("Normalized Log-Mel Spectrogram (64 bands, 16 kHz)")
    axes[1].set_xlabel("Time Frame")
    axes[1].set_ylabel("Mel Bin")
    fig.colorbar(img, ax=axes[1], fraction=0.025, pad=0.02)
    plt.tight_layout()
    return fig


st.title("Speech Emotion Recognition")
st.write("Classify vocal expression across 6 emotion categories by recording live or uploading a `.wav` file.")

models = load_models()
if not models:
    st.error("No saved models found in `models/`. Run `python train.py` first.")
    st.stop()

selected_name = st.selectbox("Select trained model", list(models.keys()))

tab_mic, tab_upload = st.tabs(["Record from Microphone", "Upload .wav File"])
with tab_mic:
    recorded_audio = st.audio_input("Record 2–5 seconds of speech", sample_rate=SAMPLE_RATE)
with tab_upload:
    uploaded_audio = st.file_uploader("Upload speech audio (.wav)", type=["wav"])

active_source = recorded_audio if recorded_audio is not None else uploaded_audio

if active_source is not None:
    raw_bytes = active_source.getvalue()
    if uploaded_audio is not None and recorded_audio is None:
        st.audio(raw_bytes, format="audio/wav")

    try:
        audio, sr, logmel, mfcc_stats = load_audio_from_bytes(raw_bytes)
    except ValueError as err:
        st.warning(str(err))
        st.stop()
    except Exception as exc:
        st.error(f"Unreadable or corrupted WAV audio: {exc}")
        st.stop()

    if st.button("Predict emotion", type="primary", use_container_width=True):
        kind, model = models[selected_name]
        if kind == "torch":
            x = torch.tensor(logmel).unsqueeze(0).unsqueeze(0)
            with torch.no_grad():
                probs = torch.softmax(model(x), dim=1).squeeze(0).numpy()
        else:
            probs = model.predict_proba(mfcc_stats.reshape(1, -1))[0]

        ranked_idx = np.argsort(probs)[::-1]
        top_idx, second_idx = int(ranked_idx[0]), int(ranked_idx[1])
        margin = float(probs[top_idx] - probs[second_idx])

        m1, m2, m3 = st.columns(3)
        m1.metric("Predicted Emotion", LABELS[top_idx].capitalize())
        m2.metric("Top Confidence", f"{probs[top_idx]:.1%}")
        m3.metric("Margin vs #2", f"+{margin:.1%}", help=f"Runner-up: {LABELS[second_idx]}")

        if probs[top_idx] < 0.35:
            st.caption("Low-confidence prediction: probabilities are spread across multiple classes.")

        prob_df = pd.DataFrame(
            {"Probability": [float(probs[i]) for i in ranked_idx]},
            index=[LABELS[i].capitalize() for i in ranked_idx],
        )
        st.bar_chart(prob_df)

        with st.expander("Inspect waveform & Log-Mel spectrogram", expanded=True):
            st.pyplot(plot_audio_diagnostics(audio, sr, logmel))

metrics_path = MODEL_DIR / "metrics.json"
if metrics_path.exists():
    st.divider()
    with st.expander("Held-out speaker-disjoint benchmark metrics"):
        st.json(json.loads(metrics_path.read_text())["results"])