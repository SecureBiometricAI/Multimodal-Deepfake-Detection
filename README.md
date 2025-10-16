# Multimodal-Deepfake-Detection
A comprehensive audio-visual deepfake detection framework that integrates facial liveness cues and speech analysis using CNN, RNN, and Transformer architectures. Features adaptive mid-late fusion with gated attention for robust detection against sophisticated deepfake attacks.
# Multimodal Deepfake Detection Framework

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.8+](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-1.9%2B-red.svg)](https://pytorch.org/)

> 🔬 Official implementation of "A Comprehensive Deepfake Detection Framework Based on Multimodal Liveness Detection and Deep Learning Integration"

## 📖 Overview

This repository contains the official implementation of our multimodal deepfake detection framework that jointly analyzes facial dynamics and speech acoustics to identify synthetic media. The system integrates state-of-the-art deep learning architectures with adaptive fusion strategies for robust detection against sophisticated deepfake attacks.

## ✨ Key Features

- **🎭 Multimodal Integration**: Simultaneous analysis of facial liveness cues and speech authenticity
- **🧠 Hybrid Architecture**: Combines CNNs (spatial features), RNNs/Temporal-Conformers (temporal modeling), and Transformers (contextual understanding)
- **🔄 Adaptive Fusion**: Feature-level concatenation and decision-level weighted fusion with gated attention mechanisms
- **🛡️ Robust Design**: Unimodal fallback mechanism for handling missing modalities and partial corruption
- **📈 High Performance**: Achieves 97.3% accuracy and 99.0% AUC on benchmark datasets

## 🏗️ Framework Architecture

- **Visual Pipeline**: MTCNN face detection → 256×256 cropping → CNN feature extraction → RNN/Transformer temporal modeling
- **Audio Pipeline**: 16kHz resampling → Log-Mel spectrogram (64 bins) → MFCC feature extraction → Acoustic analysis
- **Fusion Module**: Adaptive mid-late fusion with calibration head and gated attention

# Example: Load and run the detection framework
from models.multimodal_detector import MultimodalDetector

# Initialize the detector
detector = MultimodalDetector.from_pretrained('checkpoints/best_model.pth')

# Process a video file
prediction, confidence = detector.predict('path/to/video.mp4')
print(f"Deepfake Probability: {confidence:.4f}")

# Train with default configuration
python train.py --config configs/base_config.yaml

# Train on specific dataset
python train.py --dataset ffpp --modality both --fusion late

Benchmark Results (Mean ± Std over 3 runs)
Dataset	Accuracy	Precision	Recall	F1-Score	AUC-ROC
FaceForensics++	97.3 ± 0.2%	96.4 ± 0.3%	98.1 ± 0.2%	97.2 ± 0.2%	99.0 ± 0.1%
DFDC	96.8 ± 0.3%	95.7 ± 0.4%	97.5 ± 0.3%	96.6 ± 0.3%	98.7 ± 0.2%
FakeAVCeleb	94.2 ± 0.5%	92.5 ± 0.6%	95.3 ± 0.4%	93.8 ± 0.5%	97.4 ± 0.3%


Configuration	Accuracy	AUC-ROC	Params (M)
Face-Only (CNN)	95.2%	97.8%	25.3
Face-Only (Transformer)	95.8%	98.2%	86.7
Speech-Only	92.1%	96.5%	8.2
Full Model (Late Fusion)	97.3%	99.0%	115.3

Multimodal-Deepfake-Detection/
├── configs/                    # Training configurations and hyperparameters
│   ├── base_config.yaml        # Main training configuration
│   ├── face_config.yaml        # Face-specific model config
│   └── audio_config.yaml       # Audio-specific model config
├── data_processing/            # Data loading and preprocessing modules
│   ├── face_detection.py       # MTCNN-based face detection and alignment
│   ├── audio_processing.py     # MFCC extraction and audio preprocessing
│   └── dataset.py              # Custom dataset classes
├── models/                     # Core model architectures
│   ├── backbone/               # Feature extractors (CNN, Transformer)
│   ├── temporal/               # RNN, LSTM, Temporal-Conformer modules
│   ├── fusion/                 # Feature and decision fusion strategies
│   └── multimodal_detector.py  # Main detector class
├── training/                   # Training utilities
│   ├── train.py                # Main training script
│   ├── loss.py                 # Custom loss functions
│   └── optimizer.py            # Optimizer configurations (AdamW, Ranger)
├── evaluation/                 # Evaluation scripts and metrics
│   ├── metrics.py              # Accuracy, AUC, F1-score calculations
│   ├── cross_dataset.py        # Cross-dataset evaluation
│   └── ablation.py             # Ablation study scripts
├── docs/                       # Documentation and supplementary materials
│   ├── ablation_studies/       # Detailed ablation results
│   └── architecture/           # Model architecture diagrams
└── pretrained_models/          # Pre-trained model weights (if available)

# configs/base_config.yaml
model:
  modality: "both"           # Options: "face", "audio", "both"
  fusion_strategy: "late"    # Options: "early", "late", "adaptive"
  face_backbone: "resnet50"  # CNN backbone for face features
  audio_features: "mfcc"     # Audio feature type

training:
  optimizer: "AdamW"
  learning_rate: 1e-3
  batch_size: 32
  epochs: 50


🛡️ Content Moderation: Automatically flag synthetic media on social platforms

🔐 Identity Verification: Enhance biometric authentication systems

📰 Media Forensics: Assist journalists in verifying video authenticity

🎬 Entertainment Industry: Protect against unauthorized face/voice swapping

Computational Overhead: 165ms inference time per sample may limit real-time applications

Synchronization Dependency: Requires precise audio-visual alignment

Adversarial Robustness: Vulnerable to coordinated cross-modal attacks

Future Directions: Lightweight deployment, additional modalities (textual/physiological), enhanced adversarial defenses

