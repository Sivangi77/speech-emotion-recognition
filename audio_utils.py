import io
import numpy as np
import soundfile as sf
import librosa

SAMPLE_RATE = 16000
DURATION_SEC = 4.0
TARGET_LEN = int(SAMPLE_RATE * DURATION_SEC)
N_MELS = 64

EMOTION_MAP = {
    "01": "neutral",
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fearful",
    "07": "disgust",
}
LABELS = list(EMOTION_MAP.values())
LABEL_TO_IDX = {name: i for i, name in enumerate(LABELS)}


def waveform_to_logmel(audio: np.ndarray, sr: int) -> np.ndarray:
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != SAMPLE_RATE:
        audio = librosa.resample(audio, orig_sr=sr, target_sr=SAMPLE_RATE)

    if len(audio) < TARGET_LEN:
        audio = np.pad(audio, (0, TARGET_LEN - len(audio)))
    else:
        start = (len(audio) - TARGET_LEN) // 2
        audio = audio[start : start + TARGET_LEN]

    mel = librosa.feature.melspectrogram(
        y=audio, sr=SAMPLE_RATE, n_fft=1024, hop_length=256, n_mels=N_MELS
    )
    logmel = librosa.power_to_db(mel, ref=np.max)
    logmel = (logmel - logmel.mean()) / (logmel.std() + 1e-6)
    return logmel.astype(np.float32)  # shape: (64, 251)


def load_logmel_from_path(wav_path: str) -> np.ndarray:
    audio, sr = sf.read(wav_path, dtype="float32")
    return waveform_to_logmel(audio, sr)


def load_logmel_from_bytes(file_bytes: bytes) -> tuple[np.ndarray, int, np.ndarray]:
    audio, sr = sf.read(io.BytesIO(file_bytes), dtype="float32")
    logmel = waveform_to_logmel(audio, sr)
    return audio, sr, logmel