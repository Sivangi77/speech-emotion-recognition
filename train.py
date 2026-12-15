import json
from pathlib import Path
import joblib
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, f1_score, recall_score

from audio_utils import (
    EMOTION_MAP,
    LABELS,
    LABEL_TO_IDX,
    add_noise_snr,
    load_waveform_from_path,
    spec_augment,
    waveform_to_logmel,
    waveform_to_mfcc_stats,
)
from models import EmotionCNN, EmotionCRNN

DATA_DIR = Path("data/ravdess")
OUT_DIR = Path("models")
OUT_DIR.mkdir(exist_ok=True)

BATCH_SIZE = 32
EPOCHS = 30
SEED = 42

VAL_ACTORS = {19, 20, 21, 22}
TEST_ACTORS = {17, 18, 23, 24}


def set_seed(seed: int = SEED) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def collect_records(data_dir: Path) -> list[dict]:
    records = []
    for wav_path in sorted(data_dir.rglob("*.wav")):
        parts = wav_path.stem.split("-")
        if len(parts) != 7 or parts[0] != "03":
            continue
        emo_code, actor_id = parts[2], int(parts[6])
        if emo_code not in EMOTION_MAP:
            continue

        if actor_id in TEST_ACTORS:
            split = "test"
        elif actor_id in VAL_ACTORS:
            split = "val"
        else:
            split = "train"

        records.append({
            "path": str(wav_path),
            "label": LABEL_TO_IDX[EMOTION_MAP[emo_code]],
            "split": split,
        })
    return records


class SERDataset(Dataset):
    def __init__(
        self,
        waveforms: list[tuple[np.ndarray, int]],
        labels: list[int],
        augment: bool = False,
        seed: int = SEED,
    ):
        self.waveforms = waveforms
        self.labels = labels
        self.augment = augment
        self.rng = np.random.default_rng(seed)
        if not augment:
            self.cached_X = [waveform_to_logmel(w, sr) for w, sr in waveforms]

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        if not self.augment:
            feat = self.cached_X[idx]
        else:
            audio, sr = self.waveforms[idx]
            if self.rng.random() < 0.6:
                snr_db = float(self.rng.uniform(5.0, 20.0))
                audio = add_noise_snr(audio, snr_db, self.rng)
            feat = waveform_to_logmel(audio, sr)
            if self.rng.random() < 0.5:
                feat = spec_augment(feat, self.rng)

        x = torch.tensor(feat, dtype=torch.float32).unsqueeze(0)
        y = torch.tensor(self.labels[idx], dtype=torch.long)
        return x, y


def compute_metrics(y_true: list[int], y_pred: list[int]) -> dict:
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro")), 4),
        "uar": round(float(recall_score(y_true, y_pred, average="macro")), 4),
    }


def train_svm_baseline(
    train_wavs: list[tuple[np.ndarray, int]],
    y_train: list[int],
    test_wavs: list[tuple[np.ndarray, int]],
    noisy_test_wavs: list[tuple[np.ndarray, int]],
    y_test: list[int],
) -> dict:
    X_train = np.stack([waveform_to_mfcc_stats(w, sr) for w, sr in train_wavs])
    X_test = np.stack([waveform_to_mfcc_stats(w, sr) for w, sr in test_wavs])
    X_noisy = np.stack([waveform_to_mfcc_stats(w, sr) for w, sr in noisy_test_wavs])

    clf = Pipeline([
        ("scaler", StandardScaler()),
        ("svm", SVC(kernel="rbf", C=3.0, gamma="scale", probability=True, random_state=SEED)),
    ])
    clf.fit(X_train, y_train)
    joblib.dump(clf, OUT_DIR / "svm_baseline.joblib")

    clean_metrics = compute_metrics(y_test, clf.predict(X_test).tolist())
    noisy_metrics = compute_metrics(y_test, clf.predict(X_noisy).tolist())
    print(f"[svm] Clean Test: {clean_metrics} | 10dB Noise Test: {noisy_metrics}\n")
    return {"clean_test": clean_metrics, "noisy_10db_test": noisy_metrics}


def evaluate_torch(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[dict, float]:
    model.eval()
    criterion = nn.CrossEntropyLoss()
    preds, targets = [], []
    total_loss, total_items = 0.0, 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = criterion(logits, y)
            total_loss += float(loss.item()) * len(y)
            total_items += len(y)
            preds.extend(logits.argmax(dim=1).cpu().tolist())
            targets.extend(y.cpu().tolist())
    return compute_metrics(targets, preds), round(total_loss / max(1, total_items), 4)


def train_torch_model(
    name: str,
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    noisy_test_loader: DataLoader,
    device: torch.device,
) -> tuple[dict, dict]:
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()
    best_val_f1 = -1.0
    ckpt_path = OUT_DIR / f"{name}_best.pt"
    history = {"train_loss": [], "val_loss": [], "val_macro_f1": []}

    for epoch in range(1, EPOCHS + 1):
        model.train()
        running_loss, count = 0.0, 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item()) * len(y)
            count += len(y)

        train_loss = round(running_loss / max(1, count), 4)
        val_metrics, val_loss = evaluate_torch(model, val_loader, device)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_macro_f1"].append(val_metrics["macro_f1"])

        if val_metrics["macro_f1"] > best_val_f1:
            best_val_f1 = val_metrics["macro_f1"]
            torch.save(model.state_dict(), ckpt_path)

        if epoch % 5 == 0 or epoch == 1:
            print(
                f"[{name}] Epoch {epoch:02d}/{EPOCHS} | "
                f"train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | val_macro_f1={val_metrics['macro_f1']:.4f}"
            )

    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    clean_metrics, _ = evaluate_torch(model, test_loader, device)
    noisy_metrics, _ = evaluate_torch(model, noisy_test_loader, device)
    print(f"[{name}] Clean Test: {clean_metrics} | 10dB Noise Test: {noisy_metrics}\n")
    return {"clean_test": clean_metrics, "noisy_10db_test": noisy_metrics}, history


def main():
    set_seed()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    records = collect_records(DATA_DIR)

    train_recs = [r for r in records if r["split"] == "train"]
    val_recs = [r for r in records if r["split"] == "val"]
    test_recs = [r for r in records if r["split"] == "test"]
    print(f"Clips -> train: {len(train_recs)}, val: {len(val_recs)}, test: {len(test_recs)}")

    train_wavs = [load_waveform_from_path(r["path"]) for r in train_recs]
    val_wavs = [load_waveform_from_path(r["path"]) for r in val_recs]
    test_wavs = [load_waveform_from_path(r["path"]) for r in test_recs]

    y_train = [r["label"] for r in train_recs]
    y_val = [r["label"] for r in val_recs]
    y_test = [r["label"] for r in test_recs]

    rng = np.random.default_rng(SEED)
    noisy_test_wavs = [(add_noise_snr(w, 10.0, rng), sr) for w, sr in test_wavs]

    results = {}
    histories = {}

    # 1. Classical ML Baseline (RBF-SVM on MFCC + Delta stats)
    results["svm_mfcc"] = train_svm_baseline(train_wavs, y_train, test_wavs, noisy_test_wavs, y_test)

    clean_train_loader = DataLoader(SERDataset(train_wavs, y_train, augment=False), batch_size=BATCH_SIZE, shuffle=True)
    aug_train_loader = DataLoader(SERDataset(train_wavs, y_train, augment=True, seed=SEED), batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(SERDataset(val_wavs, y_val, augment=False), batch_size=BATCH_SIZE)
    test_loader = DataLoader(SERDataset(test_wavs, y_test, augment=False), batch_size=BATCH_SIZE)
    noisy_test_loader = DataLoader(SERDataset(noisy_test_wavs, y_test, augment=False), batch_size=BATCH_SIZE)

    # 2. Clean-trained 2D CNN & CRNN
    for name, model, loader in [
        ("cnn", EmotionCNN(len(LABELS)), clean_train_loader),
        ("crnn", EmotionCRNN(len(LABELS)), clean_train_loader),
        ("crnn_aug", EmotionCRNN(len(LABELS)), aug_train_loader),
    ]:
        set_seed(SEED)
        res, hist = train_torch_model(
            name, model.to(device), loader, val_loader, test_loader, noisy_test_loader, device
        )
        results[name] = res
        histories[name] = hist

    with open(OUT_DIR / "metrics.json", "w") as f:
        json.dump({"labels": LABELS, "results": results, "histories": histories}, f, indent=2)
    print("Saved all models, histories, and metrics to models/")


if __name__ == "__main__":
    main()