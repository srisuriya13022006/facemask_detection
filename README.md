# Face Mask Detection Experiment

This repository contains a face mask detection experiment using two different object detection approaches:

- **SSD (Single Shot MultiBox Detector)**
- **YOLO (You Only Look Once)**

The goal of this project is to compare the behavior, flexibility, and output characteristics of SSD and YOLO for face mask detection.

## Project Overview

This experiment explores how different detection architectures respond to face mask classification and localization.

### SSD
- Based on a convolutional neural network backbone.
- Uses feature maps and anchor boxes to predict object class and location in a single pass.
- Output is more flexible for varied object sizes and detailed localization.
- Well-suited to face mask detection when the bounding box and fine-grained prediction matter.

### YOLO
- An end-to-end detection model with a single output grid.
- Optimized for speed and real-time inference.
- Output is compact, but the predictions are less flexible than SSD for highly varying object shapes and small, densely packed objects.
- Good for fast inference, but may compromise some localization or fine detail.

## Key Comparison

| Model | Strength | Behavior in this experiment |
|------|----------|-----------------------------|
| SSD | CNN backbone + multi-box outputs | More flexible output, better at detailed bounding boxes and varied face positions |
| YOLO | Single-shot grid output | Faster, but not as flexible or precise in this project’s mask-detection outputs |

## Repository Contents

- `dataset.py` — data preparation utilities
- `train2.py` — training script for the detection models
- `live_mask_test.py` — live mask detection tester
- `realtimfaceyolo.py` — YOLO-based real-time face mask detector
- `ssd/` — SSD model code, including face detector and mask classifier
- `yolo/` — YOLO dataset and model resources
- `mask_detector_model.h5`, `best_model.keras`, `weights.caffemodel` — trained model files

## Usage

1. Install dependencies from `requirements.txt`.
2. Activate the Python environment from `env/` if available.
3. Place the dataset under `face-mask-detection-dataset/` or use the YOLO-formatted dataset in `yolo/`.
4. Train or test using the available scripts.

Example:
```bash
python train2.py
python live_mask_test.py
python realtimfaceyolo.py
```

## Notes on Git and Git LFS

Large model files are tracked with Git LFS to keep the repository manageable, while dataset and local environment files are ignored.

Ignored paths:
- `env/`
- `face-mask-detection-dataset/`

Tracked with Git LFS:
- `*.keras`
- `*.prototxt`
- `*.caffemodel`
- `*.pt`
- `*.h5`

## Experimental Insight

This repository is designed to show how SSD and YOLO behave differently for the same face mask detection problem. The SSD architecture delivers more flexible detection outputs, while YOLO provides faster inference with a simpler output pipeline.

Use this repository as a starting point for:
- comparing detection accuracy and speed,
- understanding mask detection tradeoffs,
- extending the project with additional model architectures.

## Contact

For questions or next steps, refer to the scripts under `ssd/` and `yolo/`, or inspect the model files stored in the repository.
