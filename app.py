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

st.set_page_config(
    page_title="Speech Emotion Recognition",
    page_icon="🎙️",
    layout="wide",
)

MODEL_DIR = Path("models")
RESULTS_DIR = Path("results")

EMOTION_BADGES = {
    "neutral": "😐 Neutral",
    "happy": "😄 Happy",
    "sad": "😢 Sad",
    "angry": "😠 Angry",
    "fearful": "😨 Fearful",
    "disgust": "🤢 Disgust",
}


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


def predict_probs(kind: str, model, logmel: np.ndarray, mfcc_stats: np.ndarray) -> np.ndarray:
    if kind == "torch":
        x = torch.tensor(logmel).unsqueeze(0).unsqueeze(0)
        with torch.no_grad():
            return torch.softmax(model(x), dim=1).squeeze(0).numpy()
    return model.predict_proba(mfcc_stats.reshape(1, -1))[0]


def plot_audio_diagnostics(audio: np.ndarray, sr: int, logmel: np.ndarray):
    fig, axes = plt.subplots(2, 1, figsize=(8.5, 4.4), facecolor="#111827")
    for ax in axes:
        ax.set_facecolor("#0B1120")
        ax.tick_params(colors="#CBD5E1", labelsize=8)
        ax.xaxis.label.set_color("#CBD5E1")
        ax.yaxis.label.set_color("#CBD5E1")
        ax.title.set_color("#F8FAFC")
        for spine in ax.spines.values():
            spine.set_color("#334155")

    times = np.arange(len(audio)) / sr
    axes[0].plot(times, audio, linewidth=0.65, color="#38BDF8")
    axes[0].set_title(f"Waveform ({len(audio) / sr:.2f}s @ {sr} Hz)", fontsize=10)
    axes[0].set_xlabel("Time (s)", fontsize=8)
    axes[0].set_ylabel("Amplitude", fontsize=8)

    img = axes[1].imshow(logmel, aspect="auto", origin="lower", cmap="magma")
    axes[1].set_title("Normalized Log-Mel Spectrogram (64 bands, 16 kHz)", fontsize=10)
    axes[1].set_xlabel("Time Frame", fontsize=8)
    axes[1].set_ylabel("Mel Bin", fontsize=8)
    cbar = fig.colorbar(img, ax=axes[1], fraction=0.022, pad=0.02)
    cbar.ax.tick_params(colors="#CBD5E1", labelsize=8)

    plt.tight_layout()
    return fig


# --- Header ---
st.title("Speech Emotion Recognition")
st.caption(
    "Speaker-independent audio classification across 6 vocal emotion categories "
    "using Log-Mel spectrograms, MFCC statistics, and PyTorch."
)

models = load_models()
if not models:
    st.error("No saved models found in `models/`. Run `python train.py` first.")
    st.stop()

# --- Main Two-Column Workspace ---
left_col, right_col = st.columns([1.05, 1.35], gap="large")

with left_col:
    with st.container(border=True):
        st.subheader("1. Audio Input")
        tab_mic, tab_upload = st.tabs(["Record Microphone", "Upload .wav File"])
        with tab_mic:
            recorded_audio = st.audio_input("Record 2–5 seconds of speech", sample_rate=SAMPLE_RATE)
        with tab_upload:
            uploaded_audio = st.file_uploader("Choose a .wav file", type=["wav"])

        active_source = recorded_audio if recorded_audio is not None else uploaded_audio

        if active_source is not None and uploaded_audio is not None and recorded_audio is None:
            st.audio(active_source.getvalue(), format="audio/wav")

    with st.container(border=True):
        st.subheader("2. Model Selection")
        selected_name = st.selectbox(
            "Primary model",
            list(models.keys()),
            help="CRNN (Noise + SpecAugment) achieves the strongest clean and noisy test Macro-F1.",
        )
        compare_all = st.toggle("Compare predictions across all 4 models", value=True)
        run_btn = st.button(
            "Analyze Emotion",
            type="primary",
            use_container_width=True,
            disabled=(active_source is None),
        )

with right_col:
    if active_source is None:
        with st.container(border=True):
            st.subheader("Prediction Results")
            st.info("Record from your microphone or upload a `.wav` file on the left, then click **Analyze Emotion**.")
    else:
        raw_bytes = active_source.getvalue()
        try:
            audio, sr, logmel, mfcc_stats = load_audio_from_bytes(raw_bytes)
        except ValueError as err:
            st.warning(str(err))
            st.stop()
        except Exception as exc:
            st.error(f"Unreadable or corrupted WAV audio: {exc}")
            st.stop()

        if run_btn:
            kind, model = models[selected_name]
            probs = predict_probs(kind, model, logmel, mfcc_stats)

            ranked_idx = np.argsort(probs)[::-1]
            top_idx, second_idx = int(ranked_idx[0]), int(ranked_idx[1])
            top_label = LABELS[top_idx]
            margin = float(probs[top_idx] - probs[second_idx])

            with st.container(border=True):
                st.subheader("Prediction Summary")
                m1, m2, m3 = st.columns(3)
                m1.metric("Predicted Emotion", EMOTION_BADGES.get(top_label, top_label.capitalize()))
                m2.metric("Confidence", f"{probs[top_idx]:.1%}")
                m3.metric(
                    "Lead over #2",
                    f"+{margin:.1%}",
                    help=f"Runner-up: {LABELS[second_idx].capitalize()} ({probs[second_idx]:.1%})",
                )

                if probs[top_idx] < 0.35:
                    st.caption("Low-confidence prediction: probability mass is split across multiple emotions.")

                prob_table = pd.DataFrame(
                    {
                        "Emotion": [EMOTION_BADGES.get(LABELS[i], LABELS[i].capitalize()) for i in ranked_idx],
                        "Probability": [float(probs[i]) for i in ranked_idx],
                    }
                )
                st.dataframe(
                    prob_table,
                    hide_index=True,
                    use_container_width=True,
                    column_config={
                        "Emotion": st.column_config.TextColumn("Emotion", width="medium"),
                        "Probability": st.column_config.ProgressColumn(
                            "Probability",
                            min_value=0.0,
                            max_value=1.0,
                            format="%.1f%%",
                        ),
                    },
                )

            if compare_all:
                with st.container(border=True):
                    st.subheader("Cross-Model Agreement")
                    rows = []
                    for m_name, (m_kind, m_obj) in models.items():
                        p = predict_probs(m_kind, m_obj, logmel, mfcc_stats)
                        best = int(np.argmax(p))
                        rows.append(
                            {
                                "Model": m_name,
                                "Top Prediction": EMOTION_BADGES.get(LABELS[best], LABELS[best].capitalize()),
                                "Confidence": float(p[best]),
                            }
                        )
                    st.dataframe(
                        pd.DataFrame(rows),
                        hide_index=True,
                        use_container_width=True,
                        column_config={
                            "Confidence": st.column_config.ProgressColumn(
                                "Confidence",
                                min_value=0.0,
                                max_value=1.0,
                                format="%.1f%%",
                            )
                        },
                    )

            with st.expander("Waveform & Log-Mel Spectrogram", expanded=True):
                st.pyplot(plot_audio_diagnostics(audio, sr, logmel))
        else:
            with st.container(border=True):
                st.subheader("Ready to Analyze")
                st.write(f"Loaded **{len(audio) / sr:.2f}s** audio clip (`{sr} Hz`). Click **Analyze Emotion** to run inference.")

# --- Bottom Benchmark Section ---
metrics_path = MODEL_DIR / "metrics.json"
if metrics_path.exists():
    st.divider()
    with st.expander("Held-Out Speaker-Disjoint Benchmark Results (RAVDESS)"):
        results = json.loads(metrics_path.read_text())["results"]
        summary_rows = [
            {
                "Model": "RBF-SVM (MFCC + Delta)",
                "Clean Accuracy": f"{results['svm_mfcc']['clean_test']['accuracy']:.2%}",
                "Clean Macro-F1": results["svm_mfcc"]["clean_test"]["macro_f1"],
                "Clean UAR": results["svm_mfcc"]["clean_test"]["uar"],
                "10 dB Noise Macro-F1": results["svm_mfcc"]["noisy_10db_test"]["macro_f1"],
            },
            {
                "Model": "2D CNN (Clean)",
                "Clean Accuracy": f"{results['cnn']['clean_test']['accuracy']:.2%}",
                "Clean Macro-F1": results["cnn"]["clean_test"]["macro_f1"],
                "Clean UAR": results["cnn"]["clean_test"]["uar"],
                "10 dB Noise Macro-F1": results["cnn"]["noisy_10db_test"]["macro_f1"],
            },
            {
                "Model": "CRNN (Clean)",
                "Clean Accuracy": f"{results['crnn']['clean_test']['accuracy']:.2%}",
                "Clean Macro-F1": results["crnn"]["clean_test"]["macro_f1"],
                "Clean UAR": results["crnn"]["clean_test"]["uar"],
                "10 dB Noise Macro-F1": results["crnn"]["noisy_10db_test"]["macro_f1"],
            },
            {
                "Model": "CRNN (Noise + SpecAugment)",
                "Clean Accuracy": f"{results['crnn_aug']['clean_test']['accuracy']:.2%}",
                "Clean Macro-F1": results["crnn_aug"]["clean_test"]["macro_f1"],
                "Clean UAR": results["crnn_aug"]["clean_test"]["uar"],
                "10 dB Noise Macro-F1": results["crnn_aug"]["noisy_10db_test"]["macro_f1"],
            },
        ]
        st.dataframe(pd.DataFrame(summary_rows), hide_index=True, use_container_width=True)