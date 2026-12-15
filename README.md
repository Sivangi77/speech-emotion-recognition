# Speech Emotion Recognition

An applied audio machine learning and deep learning project that classifies short speech recordings into six emotion categories (`neutral`, `happy`, `sad`, `angry`, `fearful`, `disgust`) using Log-Mel spectrograms, MFCC features, PyTorch, and Streamlit.

> **Scope note:** Models are trained on acted benchmark speech from RAVDESS. Predictions represent vocal expression categories defined by the dataset, not a person's actual internal emotional state.

## Overview

- **Dataset:** RAVDESS speech subset containing 1,056 recordings from 24 actors. The `calm` and `surprised` categories are excluded.
- **Speaker-Disjoint Split:** Actors are separated across training, validation, and testing to evaluate generalization to unseen speakers.
  - Training: Actors 01–16 (704 clips)
  - Validation: Actors 19–22 (176 clips)
  - Testing: Actors 17–18 and 23–24 (176 clips)
- **Audio Preprocessing (`audio_utils.py`):** Converts audio to mono, resamples it to 16 kHz, and pads or crops recordings to 4 seconds (64,000 samples).
- **Feature Extraction:** Generates 64-band Log-Mel spectrograms of shape `(1, 64, 251)` for deep learning models and 80-dimensional MFCC and delta summary features for the classical baseline.

## Models Implemented

1. **RBF-SVM Baseline:** Uses `StandardScaler` and an RBF-kernel Support Vector Machine trained on MFCC and delta summary statistics.
2. **2D CNN:** Uses three convolutional blocks with batch normalization, ReLU activation, max pooling, and global average pooling.
3. **CRNN (CNN + BiGRU):** Combines convolutional layers for feature extraction with a Bidirectional GRU to learn temporal patterns across 62 time frames.
4. **CRNN with Noise and SpecAugment:** Uses the CRNN architecture with training-time Gaussian noise augmentation (5–20 dB SNR) and SpecAugment time and frequency masking to improve robustness.

## Test Results

All models are evaluated using the same speaker-disjoint test set.

| Model | Clean Accuracy | Clean Macro-F1 | Clean UAR | 10 dB Noise Macro-F1 |
|---|---:|---:|---:|---:|
| RBF-SVM (MFCC + Delta) | 47.16% | 0.4452 | 0.4479 | 0.0967 |
| 2D CNN (Clean) | 35.80% | 0.3027 | 0.3281 | 0.0602 |
| CRNN (Clean) | 57.39% | 0.5417 | 0.5417 | 0.1167 |
| **CRNN (Noise + SpecAugment)** | **58.52%** | **0.5501** | **0.5729** | **0.6036** |

### Key Findings

- **Temporal modeling improves performance:** The CRNN achieved a Macro-F1 of 0.5417, outperforming the 2D CNN (0.3027) and RBF-SVM baseline (0.4452).
- **Data augmentation improves noise robustness:** The clean-trained CRNN achieved only 0.1167 Macro-F1 under 10 dB Gaussian noise. Training with noise augmentation and SpecAugment improved noisy-test Macro-F1 to 0.6036.
- **Improved clean performance:** The augmented CRNN also achieved the best clean Macro-F1 (0.5501) and clean accuracy (58.52%) among the evaluated models.

## Evaluation Visualizations

### Model Comparison

![Model Comparison](results/model_comparison.png)

### Training and Validation Curves

![Training Curves](results/training_curves.png)

### CRNN Confusion Matrix

![CRNN Confusion Matrix](results/confusion_matrix_crnn.png)

## Project Structure

```text
Speech-Emotion-Recognition/
│
├── audio_utils.py       # Audio preprocessing and feature extraction
├── models.py            # CNN and CRNN model architectures
├── train.py             # Model training and evaluation
├── plot_results.py      # Generates evaluation visualizations
├── app.py               # Streamlit inference application
├── requirements.txt     # Python dependencies
├── README.md            # Project documentation
│
├── models/
│   ├── *.pt             # Trained PyTorch checkpoints
│   ├── *.joblib         # Saved classical ML model
│   └── metrics.json     # Evaluation metrics
│
└── results/
    ├── model_comparison.png
    ├── training_curves.png
    └── confusion_matrix_crnn.png
```

## Tech Stack

- **Language:** Python 3.11
- **Audio Processing:** Librosa, SoundFile
- **Numerical Computing:** NumPy, Pandas
- **Machine Learning:** Scikit-learn
- **Deep Learning:** PyTorch
- **Visualization:** Matplotlib
- **Application:** Streamlit

## Setup and Usage

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/Speech-Emotion-Recognition.git
cd Speech-Emotion-Recognition
```

### 2. Create and Activate a Virtual Environment

**Windows PowerShell:**

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**Git Bash:**

```bash
py -3.11 -m venv .venv
source .venv/Scripts/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Download the Dataset

Download the RAVDESS dataset and place the `Actor_01` through `Actor_24` folders inside:

```text
data/ravdess/
```

The expected directory structure is:

```text
data/
└── ravdess/
    ├── Actor_01/
    ├── Actor_02/
    ├── ...
    └── Actor_24/
```

### 5. Train and Evaluate the Models

```bash
python train.py
```

This runs the training and evaluation pipeline and saves the trained models and metrics.

### 6. Generate Evaluation Charts

```bash
python plot_results.py
```

The generated visualizations are saved in the `results/` directory.

### 7. Run the Streamlit Application

```bash
streamlit run app.py
```

Upload a WAV recording to view the predicted emotion probabilities and audio visualizations.

## Evaluation Metrics

- **Accuracy:** Percentage of correctly classified recordings.
- **Macro-F1:** Average F1-score across all emotion classes, giving each class equal importance.
- **UAR (Unweighted Average Recall):** Average recall across all emotion classes.
- **Noise Robustness:** Macro-F1 measured on recordings corrupted with additive Gaussian noise at 10 dB SNR.

## Limitations

- The model is trained on acted North American English speech from RAVDESS and may not generalize to spontaneous conversations, different accents, or diverse recording conditions.
- Noise robustness is evaluated using synthetic additive white Gaussian noise, not real-world background conversations or room reverberation.
- Emotion classification is limited to the six categories represented in the selected dataset.
- Model predictions should not be interpreted as reliable measurements of a person's actual emotional state.

## Future Improvements

- Evaluate performance on additional datasets such as CREMA-D.
- Experiment with pretrained speech representations such as Wav2Vec 2.0 and HuBERT.
- Explore additional audio features such as pitch, chroma, and delta-delta coefficients.
- Improve robustness using real-world noise and room reverberation augmentation.
- Expand the application with additional model comparisons and detailed per-class evaluation.