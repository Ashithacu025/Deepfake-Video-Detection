# Deepfake-Video-Detection
Deepfake Video Detection System is an AI-powered visual forensics system that detects deepfake videos, AI-generated human images, and artificially inserted objects using EfficientNet-B3, CLIP, Logistic Regression, and U-Net. Built with Python, Flask, OpenCV, and deep learning techniques.
# 🔍 TruthLens AI – Deepfake & Visual Manipulation Detection

## 📌 Project Overview

**TruthLens AI** is an AI-powered visual forensics system designed to detect deepfake videos, AI-generated human images, and artificially inserted objects in images. The system uses advanced deep learning and machine learning techniques to identify manipulated visual content and provide detection results with confidence scores and visual evidence.

The project consists of three specialized detection modules integrated through a common web-based interface.

## 🎯 Key Features

- **Deepfake Video Detection:** Identifies face-swapped and manipulated facial content using deep learning.
- **AI-Generated Human Detection:** Distinguishes between real human images and AI-generated images.
- **Object Insertion Detection:** Identifies artificially inserted objects and highlights suspicious regions.
- **Video Frame Analysis:** Extracts and analyses selected video frames to detect manipulation.
- **Visual Evidence:** Displays confidence scores, frame-level predictions, and suspicious-region heatmaps.
- **Interactive Dashboard:** Provides a user-friendly interface for uploading media and viewing detection results.
- **Detection History & Analytics:** Provides access to previous detection results and analytical information.

## 🧠 Detection Modules & Methodologies

### 1. Deepfake Video Detection
- Uses **EfficientNet-B3** for real and fake facial image classification.
- Uses **MTCNN** for face detection and extraction.
- Uses **OpenCV** for video frame extraction and preprocessing.
- Analyses selected video frames and combines their prediction scores to determine the final result.

### 2. AI-Generated Human Detection
- Uses **CLIP ViT-L/14** for visual feature extraction.
- Uses **Logistic Regression** for real and AI-generated image classification.
- Analyses multiple image crops to identify synthetic visual patterns.
- Aggregates frame-level predictions for video analysis.

### 3. Object Insertion Detection
- Uses **Spatial Rich Model (SRM)** filters to extract image noise features.
- Uses **U-Net with ResNet34 encoder** for manipulation detection and localization.
- Generates segmentation masks and heatmaps to highlight potentially inserted objects.

## 🛠️ Technologies Used

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Deep Learning | TensorFlow / PyTorch |
| Models | EfficientNet-B3, CLIP, U-Net |
| Machine Learning | Logistic Regression |
| Computer Vision | OpenCV, MTCNN |
| Image Processing | PIL, NumPy |
| Backend | Flask |
| Frontend | HTML, CSS, JavaScript |

## ⚙️ System Workflow

1. User selects the required detection module.
2. An image or video is uploaded through the web interface.
3. The Flask backend receives and validates the uploaded media.
4. The selected detection model performs preprocessing and analysis.
5. The model generates predictions and confidence scores.
6. Suspicious regions, heatmaps, or analysed video frames are prepared where applicable.
7. The final results are displayed on the dashboard.

## 📂 Dataset Sources

The project uses datasets and image sources for training and evaluation, including:

- **FaceForensics++** – Face manipulation and deepfake video data.
- **FFHQ** – Real human face images.
- **MS COCO** – Real-world images.
- **DEFACTO** – Image forgery and manipulation data.
- **Stable Diffusion 1.5 and SDXL-Turbo** – AI-generated images.

## 📊 Results & Evaluation

The system was evaluated using separate test samples for its detection modules.

- Deepfake detection was tested using real and manipulated video samples.
- AI-generated human detection was evaluated on AI-generated and real videos.
- Object insertion detection was evaluated using manipulated and authentic images.

The observed results demonstrate the system's ability to identify different forms of visual manipulation. However, detection performance may vary depending on image quality, compression, lighting, and unseen manipulation techniques.

## 🚀 Future Enhancements

- Improve detection accuracy using larger and more diverse datasets.
- Enhance detection of newly developed deepfake generation techniques.
- Introduce real-time video analysis.
- Improve robustness against compression and image-quality variations.
- Extend the system to support additional forms of digital media manipulation.

## ⚠️ Limitations

- Detection performance may vary with input quality and unfamiliar manipulation techniques.
- The system focuses on visual content and does not analyse audio.
- It does not explicitly model temporal changes across video frames.
- Predictions should be treated as assistance for visual verification, not conclusive proof of authenticity.

## 👩‍💻 Project Information

**Project Name:** TruthLens AI – Deepfake & Visual Manipulation Detection

**Domain:** Artificial Intelligence, Machine Learning and Computer Vision

**Purpose:** To identify manipulated digital media and support visual content authenticity verification.

---

*TruthLens AI aims to improve digital media trust by combining multiple AI-based detection techniques into a unified visual forensics platform.*
