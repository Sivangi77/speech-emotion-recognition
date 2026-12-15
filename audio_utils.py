import io
import numpy as np
import soundfile as sf
import librosa

SAMPLE_RATE = 16000
DURATION_SEC = 4.0
TARGET_LEN = int(SAMPLE_RATE * DURATION_SEC)
N_MELS = 64
N_MFCC = 20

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


def trim_silence(audio: np.ndarray, top_db: float = 25.0) -> np.ndarray:
    trimmed, _ = librosa.effects.trim(audio, top_db=top_db)
    # Keep original if trimming removes almost everything
    if len(trimmed) < int(0.3 * SAMPLE_RATE):
        return audio
    return trimmed


def standardize_waveform(audio: np.ndarray, sr: int) -> np.ndarray:
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != SAMPLE_RATE:
        audio = librosa.resample(audio, orig_sr=sr, target_sr=SAMPLE_RATE)

    audio = trim_silence(audio, top_db=25.0)

    if len(audio) < TARGET_LEN:
        audio = np.pad(audio, (0, TARGET_LEN - len(audio)))
    else:
        start = (len(audio) - TARGET_LEN) // 2
        audio = audio[start : start + TARGET_LEN]
    return audio.astype(np.float32)


def add_noise_snr(audio: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    sig_power = float(np.mean(audio ** 2)) + 1e-12
    noise_power = sig_power / (10.0 ** (snr_db / 10.0))
    noise = rng.normal(0.0, np.sqrt(noise_power), size=audio.shape).astype(np.float32)
    return audio + noise


def augment_waveform(audio: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    aug = audio.astype(np.float32).copy()
    # Simulate varying microphone distance / auto-gain levels
    if rng.random() < 0.7:
        gain = float(rng.uniform(0.5, 1.5))
        aug = aug * gain
    # Simulate ambient room / mic noise
    if rng.random() < 0.6:
        snr_db = float(rng.uniform(5.0, 20.0))
        aug = add_noise_snr(aug, snr_db, rng)
    return aug


def waveform_to_logmel(audio: np.ndarray, sr: int) -> np.ndarray:
    clip = standardize_waveform(audio, sr)
    mel = librosa.feature.melspectrogram(
        y=clip, sr=SAMPLE_RATE, n_fft=1024, hop_length=256, n_mels=N_MELS
    )
    logmel = librosa.power_to_db(mel, ref=np.max)
    logmel = (logmel - logmel.mean()) / (logmel.std() + 1e-6)
    return logmel.astype(np.float32)


def waveform_to_mfcc_stats(audio: np.ndarray, sr: int) -> np.ndarray:
    clip = standardize_waveform(audio, sr)
    mfcc = librosa.feature.mfcc(
        y=clip, sr=SAMPLE_RATE, n_mfcc=N_MFCC, n_fft=1024, hop_length=256
    )
    delta = librosa.feature.delta(mfcc)
    features = np.concatenate(
        [mfcc.mean(axis=1), mfcc.std(axis=1), delta.mean(axis=1), delta.std(axis=1)]
    )
    return features.astype(np.float32)


def spec_augment(
    logmel: np.ndarray,
    rng: np.random.Generator,
    freq_mask_width: int = 8,
    time_mask_width: int = 24,
) -> np.ndarray:
    aug = logmel.copy()
    n_mels, n_steps = aug.shape

    f = int(rng.integers(0, freq_mask_width + 1))
    if f > 0:
        f0 = int(rng.integers(0, max(1, n_mels - f)))
        aug[f0 : f0 + f, :] = 0.0

    t = int(rng.integers(0, time_mask_width + 1))
    if t > 0:
        t0 = int(rng.integers(0, max(1, n_steps - t)))
        aug[:, t0 : t0 + t] = 0.0

    return aug


def load_waveform_from_path(wav_path: str) -> tuple[np.ndarray, int]:
    audio, sr = sf.read(wav_path, dtype="float32")
    if audio.size == 0:
        raise ValueError(f"Empty audio file: {wav_path}")
    return audio, sr


def load_audio_from_bytes(file_bytes: bytes) -> tuple[np.ndarray, int, np.ndarray, np.ndarray]:
    audio, sr = sf.read(io.BytesIO(file_bytes), dtype="float32")
    if audio.size == 0:
        raise ValueError("Uploaded file contains no audio samples.")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    duration = len(audio) / float(sr)
    if duration < 0.3:
        raise ValueError(f"Audio is too short ({duration:.2f}s). Provide at least 0.3s of speech.")
    if duration > 30.0:
        raise ValueError(f"Audio is too long ({duration:.1f}s). Keep clips under 30s.")

    logmel = waveform_to_logmel(audio, sr)
    mfcc_stats = waveform_to_mfcc_stats(audio, sr)
    return audio, sr, logmel, mfcc_stats