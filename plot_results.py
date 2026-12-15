import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import torch
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

from audio_utils import LABELS, load_waveform_from_path, waveform_to_logmel
from models import EmotionCRNN
from train import DATA_DIR, collect_records

RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)
MODEL_DIR = Path("models")


def save_comparison_chart(data: dict):
    model_keys = ["svm_mfcc", "cnn", "crnn", "crnn_aug"]
    display_names = ["RBF-SVM\n(MFCC)", "2D CNN\n(Clean)", "CRNN\n(Clean)", "CRNN\n(Noise+SpecAug)"]
    colors = ["#94a3b8", "#64748b", "#2563eb", "#059669"]

    metrics = [
        ("Clean Macro-F1", lambda m: data[m]["clean_test"]["macro_f1"]),
        ("Clean UAR", lambda m: data[m]["clean_test"]["uar"]),
        ("10 dB Noise Macro-F1", lambda m: data[m]["noisy_10db_test"]["macro_f1"]),
    ]

    x = np.arange(len(metrics))
    width = 0.19
    fig, ax = plt.subplots(figsize=(9, 4.5))

    for i, (m_key, label, color) in enumerate(zip(model_keys, display_names, colors)):
        vals = [fn(m_key) for _, fn in metrics]
        offset = (i - 1.5) * width
        bars = ax.bar(x + offset, vals, width, label=label.replace("\n", " "), color=color)
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.2f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                fontsize=8,
            )

    ax.set_ylabel("Score")
    ax.set_title("Speaker-Disjoint Test Performance Across Models & Noise Conditions")
    ax.set_xticks(x)
    ax.set_xticklabels([m[0] for m in metrics])
    ax.set_ylim(0, 0.75)
    ax.legend(loc="upper right")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "model_comparison.png", dpi=160)
    plt.close(fig)


def save_training_curves(histories: dict):
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
    epochs = np.arange(1, len(histories["crnn"]["train_loss"]) + 1)

    for key, label, style in [
        ("cnn", "2D CNN (Clean)", "--"),
        ("crnn", "CRNN (Clean)", "-"),
        ("crnn_aug", "CRNN (Augmented)", "-"),
    ]:
        axes[0].plot(epochs, histories[key]["val_loss"], linestyle=style, label=f"{label} Val Loss")
        axes[1].plot(epochs, histories[key]["val_macro_f1"], linestyle=style, label=label)

    axes[0].plot(epochs, histories["crnn_aug"]["train_loss"], linestyle=":", color="#059669", label="CRNN (Aug) Train Loss")
    axes[0].set_title("Training & Validation Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].grid(True, linestyle="--", alpha=0.35)
    axes[0].legend(fontsize=8)

    axes[1].set_title("Validation Macro-F1 Progression")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Macro-F1")
    axes[1].grid(True, linestyle="--", alpha=0.35)
    axes[1].legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "training_curves.png", dpi=160)
    plt.close(fig)


def save_confusion_matrix(ckpt_name: str, title: str, out_filename: str):
    records = [r for r in collect_records(DATA_DIR) if r["split"] == "test"]
    model = EmotionCRNN(num_classes=len(LABELS))
    model.load_state_dict(torch.load(MODEL_DIR / ckpt_name, map_location="cpu", weights_only=True))
    model.eval()

    y_true, y_pred = [], []
    with torch.no_grad():
        for r in records:
            w, sr = load_waveform_from_path(r["path"])
            x = torch.tensor(waveform_to_logmel(w, sr)).unsqueeze(0).unsqueeze(0)
            pred = int(model(x).argmax(dim=1).item())
            y_true.append(r["label"])
            y_pred.append(pred)

    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=LABELS)
    disp.plot(ax=ax, cmap="Blues", colorbar=False, xticks_rotation=30)
    ax.set_title(title)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / out_filename, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    payload = json.loads((MODEL_DIR / "metrics.json").read_text())
    save_comparison_chart(payload["results"])
    save_training_curves(payload["histories"])
    save_confusion_matrix(
        "crnn_aug_best.pt",
        "CRNN (Augmented) Confusion Matrix — Clean Test Speakers",
        "confusion_matrix_crnn.png",
    )
    print("Saved model_comparison.png, training_curves.png, and confusion_matrix_crnn.png to results/")