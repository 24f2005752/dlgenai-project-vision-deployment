# Industrial Surface Defect Segmentation

## 🚀 Live Demo
**[Click here to try the deployed Web App on Hugging Face Spaces!](https://huggingface.co/spaces/Rudraaaaaaaaaaaaa/surface-defect-deployment)**
*(Note: Powered by Hugging Face ZeroGPU)*

## 📖 Project Overview
This project builds an AI inspection system to find surface anomalies in industrial images, identify their type (4 classes), and mark exactly which pixels they cover using a U-Net++ architecture.

## 🧠 Model Architecture
*   **Architecture:** U-Net++ (Nested U-Net)
*   **Encoder:** ResNeXt50 (pretrained on ImageNet)
*   **Attention:** SCSE (Spatial and Channel Squeeze-and-Excitation) in the decoder.
*   **Aux Classifier:** Added a dual-pool classification head to predict image-level defect presence, heavily reducing false positives.

## 📊 Results
*   **Competition Metric (OOF Tuned):** 0.7599
*   **Foreground Dice:** 0.6778
*   **False Positive Score:** 0.9983
*   **Empty Accuracy:** 0.8576

## 🛠️ Repository Contents
*   `notebook.ipynb`: The full Kaggle training pipeline (EDA, Training Loop, Tuning, Inference).
*   `app.py`: The Gradio web interface for deployment.
*   `model.py`: The model class definition for the web app to load the weights.
*   `requirements.txt`: Required Python libraries for the app.
