import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import torch
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

from audio_utils import LABELS, load_logmel_from_path
from models import EmotionCNN, EmotionCRNN
from train import DATA_DIR, TEST_ACTORS, collect_records

RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)
MODEL_DIR = Path("models")


def save_comparison_chart():
    data = json.loads((MODEL_DIR / "metrics.json").read_text())["results"]
    metrics = ["Clean Macro-F1", "Clean UAR", "10 dB Noise Macro-F1"]
    cnn_vals = [
        data["cnn"]["clean_test"]["macro_f1"],
        data["cnn"]["clean_test"]["uar"],
        data["cnn"]["noisy_10db_test"]["macro_f1"],
    ]
    crnn_vals = [
        data["crnn"]["clean_test"]["macro_f1"],
        data["crnn"]["clean_test"]["uar"],
        data["crnn"]["noisy_10db_test"]["macro_f1"],
    ]

    x = np.arange(len(metrics))
    width = 0.34
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    b1 = ax.bar(x - width / 2, cnn_vals, width, label="2D CNN", color="#64748b")
    b2 = ax.bar(x + width / 2, crnn_vals, width, label="CRNN (CNN + BiGRU)", color="#2563eb")

    ax.set_ylabel("Score")
    ax.set_title("Speaker-Disjoint Test Performance (RAVDESS)")
    ax.set_xticks(x)
    ax.set_xticklabels(metrics)
    ax.set_ylim(0, 0.72)
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.2f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                fontsize=9,
            )

    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "model_comparison.png", dpi=160)
    plt.close(fig)


def save_crnn_confusion_matrix():
    records = [r for r in collect_records(DATA_DIR) if r["split"] == "test"]
    model = EmotionCRNN(num_classes=len(LABELS))
    model.load_state_dict(torch.load(MODEL_DIR / "crnn_best.pt", map_location="cpu", weights_only=True))
    model.eval()

    y_true, y_pred = [], []
    with torch.no_grad():
        for r in records:
            x = torch.tensor(load_logmel_from_path(r["path"])).unsqueeze(0).unsqueeze(0)
            pred = int(model(x).argmax(dim=1).item())
            y_true.append(r["label"])
            y_pred.append(pred)

    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=LABELS)
    disp.plot(ax=ax, cmap="Blues", colorbar=False, xticks_rotation=30)
    ax.set_title("CRNN Confusion Matrix — Held-Out Test Speakers")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "confusion_matrix_crnn.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    save_comparison_chart()
    save_crnn_confusion_matrix()
    print("Saved charts to results/")