import json
from pathlib import Path
import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score, f1_score, recall_score

from audio_utils import (
    EMOTION_MAP,
    LABELS,
    LABEL_TO_IDX,
    load_logmel_from_path,
    waveform_to_logmel,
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
    def __init__(self, features: list[np.ndarray], labels: list[int]):
        self.X = features
        self.y = labels

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int):
        x = torch.tensor(self.X[idx]).unsqueeze(0)  # (1, 64, 251)
        y = torch.tensor(self.y[idx], dtype=torch.long)
        return x, y


def add_noise_snr(audio: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    sig_power = np.mean(audio ** 2) + 1e-12
    noise_power = sig_power / (10 ** (snr_db / 10.0))
    noise = rng.normal(0.0, np.sqrt(noise_power), size=audio.shape).astype(np.float32)
    return audio + noise


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> dict:
    model.eval()
    preds, targets = [], []
    with torch.no_grad():
        for x, y in loader:
            logits = model(x.to(device))
            preds.extend(logits.argmax(dim=1).cpu().tolist())
            targets.extend(y.tolist())
    return {
        "accuracy": round(float(accuracy_score(targets, preds)), 4),
        "macro_f1": round(float(f1_score(targets, preds, average="macro")), 4),
        "uar": round(float(recall_score(targets, preds, average="macro")), 4),
    }


def train_model(
    name: str,
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    noisy_test_loader: DataLoader,
    device: torch.device,
) -> dict:
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()
    best_val_f1 = -1.0
    ckpt_path = OUT_DIR / f"{name}_best.pt"

    for epoch in range(1, EPOCHS + 1):
        model.train()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()

        val_metrics = evaluate(model, val_loader, device)
        if val_metrics["macro_f1"] > best_val_f1:
            best_val_f1 = val_metrics["macro_f1"]
            torch.save(model.state_dict(), ckpt_path)

        if epoch % 5 == 0 or epoch == 1:
            print(f"[{name}] Epoch {epoch:02d}/{EPOCHS} | val_macro_f1={val_metrics['macro_f1']:.4f}")

    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    clean_metrics = evaluate(model, test_loader, device)
    noisy_metrics = evaluate(model, noisy_test_loader, device)
    print(f"[{name}] Clean Test: {clean_metrics} | 10dB Noise Test: {noisy_metrics}\n")
    return {"clean_test": clean_metrics, "noisy_10db_test": noisy_metrics}


def main():
    set_seed()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    records = collect_records(DATA_DIR)

    train_recs = [r for r in records if r["split"] == "train"]
    val_recs = [r for r in records if r["split"] == "val"]
    test_recs = [r for r in records if r["split"] == "test"]
    print(f"Clips -> train: {len(train_recs)}, val: {len(val_recs)}, test: {len(test_recs)}")

    train_ds = SERDataset([load_logmel_from_path(r["path"]) for r in train_recs], [r["label"] for r in train_recs])
    val_ds = SERDataset([load_logmel_from_path(r["path"]) for r in val_recs], [r["label"] for r in val_recs])
    test_ds = SERDataset([load_logmel_from_path(r["path"]) for r in test_recs], [r["label"] for r in test_recs])

    # Build deterministic 10 dB noisy copy of test set
    rng = np.random.default_rng(SEED)
    noisy_features = []
    for r in test_recs:
        audio, sr = sf.read(r["path"], dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        noisy_features.append(waveform_to_logmel(add_noise_snr(audio, 10.0, rng), sr))
    noisy_test_ds = SERDataset(noisy_features, [r["label"] for r in test_recs])

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE)
    noisy_test_loader = DataLoader(noisy_test_ds, batch_size=BATCH_SIZE)

    results = {}
    for name, model in [("cnn", EmotionCNN(len(LABELS))), ("crnn", EmotionCRNN(len(LABELS)))]:
        results[name] = train_model(
            name, model.to(device), train_loader, val_loader, test_loader, noisy_test_loader, device
        )

    with open(OUT_DIR / "metrics.json", "w") as f:
        json.dump({"labels": LABELS, "results": results}, f, indent=2)
    print("Saved models and metrics to models/")


if __name__ == "__main__":
    main()