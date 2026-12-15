
# Speech Emotion Recognition

A deep learning-based audio classification project that predicts six emotions from speech recordings using Log-Mel spectrograms and PyTorch.

## Overview

The project compares two deep learning architectures for speech emotion recognition:

- **Dataset:** RAVDESS speech dataset (1,056 utterances from 24 speakers).
- **Emotion Classes:** Neutral, Happy, Sad, Angry, Fearful, and Disgust.
- **Audio Processing:** Mono audio resampled to 16 kHz and padded or cropped to 4 seconds.
- **Feature Extraction:** 64-bin normalized Log-Mel spectrograms of shape `(1, 64, 251)`.
- **Models:** 2D CNN and CRNN (CNN + Bidirectional GRU).
- **Evaluation:** Speaker-independent train, validation, and test splits.

## Model Performance

Test results using speaker-disjoint evaluation:

| Model | Clean Accuracy | Clean Macro-F1 | Clean UAR | 10 dB Noise Macro-F1 |
|---|---:|---:|---:|---:|
| 2D CNN | 35.23% | 0.3480 | 0.3490 | 0.1023 |
| CRNN (CNN + BiGRU) | **57.39%** | **0.5411** | **0.5417** | 0.1225 |

The CRNN outperforms the baseline CNN by capturing both spatial features from spectrograms and temporal dependencies in speech.

![Model Comparison](results/model_comparison.png)

![CRNN Confusion Matrix](results/confusion_matrix_crnn.png)

## Project Structure

```text
speechEmotion/
├── data/
│   └── ravdess/
│       ├── Actor_01/
│       ├── Actor_02/
│       └── ...
├── .venv/
├── train.py
├── app.py
├── requirements.txt
└── README.md
```

## Installation

### 1. Clone the repository

```bash
git clone <your-repository-url>
cd speechEmotion
```

### 2. Create a virtual environment

Python 3.11 is recommended.

```bash
py -3.11 -m venv .venv
```

### 3. Activate the environment

**Windows (Git Bash):**

```bash
source .venv/Scripts/activate
```

**Windows (PowerShell):**

```powershell
.\.venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

## Dataset Setup

1. Download the RAVDESS dataset.
2. Use the speech audio subset.
3. Place the `Actor_01` to `Actor_24` folders inside:

```text
data/ravdess/
```

The project uses six emotion categories. Calm and surprised recordings are excluded.

## Training

Run the training script:

```bash
python train.py
```

This trains and evaluates the CNN and CRNN models using the configured dataset splits.

## Running the Application

Launch the Streamlit application:

```bash
streamlit run app.py
```

The application provides an interface for testing speech emotion predictions.

## Limitations

- The model is trained on acted studio recordings, which may differ from spontaneous real-world speech.
- Performance drops significantly under noisy conditions.
- The models are currently evaluated on a limited set of six emotion categories.

**Future Improvement:** Introduce noise augmentation during training to improve robustness under noisy audio conditions.
