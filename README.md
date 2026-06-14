<div align="center">
  <h1>🔬 DermaScan: Skin Cancer Detection System</h1>
  <p>
    <strong>A high-efficiency deep learning web application capable of detecting 7 different types of skin cancer from dermoscopic images.</strong>
  </p>
  <p>
    <a href="https://github.com/pravinkodle19/DermaScan/commits/main">
      <img src="https://img.shields.io/github/last-commit/pravinkodle19/DermaScan?style=flat-square&color=5D5FEF" alt="Last Commit">
    </a>
    <a href="https://www.python.org/">
      <img src="https://img.shields.io/badge/Python-3.9+-blue.svg?style=flat-square&logo=python&logoColor=white" alt="Python">
    </a>
    <a href="https://www.tensorflow.org/">
      <img src="https://img.shields.io/badge/TensorFlow-2.15+-FF6F00.svg?style=flat-square&logo=tensorflow&logoColor=white" alt="TensorFlow">
    </a>
    <a href="https://streamlit.io/">
      <img src="https://img.shields.io/badge/Streamlit-1.30+-FF4B4B.svg?style=flat-square&logo=streamlit&logoColor=white" alt="Streamlit">
    </a>
  </p>
</div>

<br/>

## 📖 Overview

DermaScan is an AI-powered diagnostic tool designed to assist in the early detection and classification of skin lesions. Leveraging a highly efficient **MobileNetV2** transfer learning architecture, the model runs swiftly on both CPU and GPU environments without compromising on accuracy.

The application features a sleek, dark-themed **Streamlit** user interface, allowing users to upload dermoscopic images and receive real-time diagnostic predictions alongside confidence scores.

### Features
- ⚡ **High-Efficiency Inference:** Powered by MobileNetV2, optimized for web deployment.
- 🎨 **Modern UI:** A responsive, animated, glassmorphism-inspired dark mode interface.
- 📊 **Detailed Diagnostics:** Provides probability breakdowns across all 7 cancer classes.
- 📄 **PDF Reporting:** Automatically generates downloadable PDF diagnostic reports.
- 🧠 **Optimized Training Pipeline:** Utilizes `tf.data` for seamless handling of massive datasets.

---

## 🗄️ Dataset

This model is trained on the renowned **HAM10000** dataset (Human Against Machine with 10000 training images), a massive collection of dermatoscopic images of common pigmented skin lesions. 

🔗 **[Download the Dataset from Kaggle](https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000)**

*Note: The dataset is over 2.5GB and is explicitly ignored in this repository. If you wish to retrain the model locally, please download the dataset from Kaggle and place the images in the `dataset/` folder.*

---

## 🧬 Supported Classifications

DermaScan is capable of identifying the following 7 diagnostic categories:
1. **Actinic keratoses and intraepithelial carcinoma / Bowen's disease** (`akiec`)
2. **Basal cell carcinoma** (`bcc`)
3. **Benign keratosis-like lesions** (`bkl`)
4. **Dermatofibroma** (`df`)
5. **Melanoma** (`mel`)
6. **Melanocytic nevi** (`nv`)
7. **Vascular lesions** (`vasc`)

---

## 🚀 Getting Started (Local Development)

### Prerequisites
Make sure you have Python 3.9+ installed on your machine.

### Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/pravinkodle19/DermaScan.git
   cd DermaScan
   ```

2. **Create a virtual environment (Recommended):**
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # On Windows use: .venv\Scripts\activate
   ```

3. **Install the dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

### Running the Application

To launch the web interface locally:
```bash
streamlit run app.py
```
The app will automatically open in your browser at `http://localhost:8501`.

---

## 🧠 Retraining the Model

If you wish to retrain or fine-tune the model:

1. Download the HAM10000 dataset from the link above.
2. Extract all images into the `dataset/` directory.
3. Ensure the `HAM10000_metadata.csv` file is in the `dataset/` directory.
4. Run the training script:
   ```bash
   python train.py
   ```
The new model (`skin_cancer_model.keras`) and label encoder (`class_names.pkl`) will be automatically saved to the `models/` directory.

---

## ☁️ Deployment

DermaScan is perfectly optimized to be deployed on **Streamlit Community Cloud** or **Hugging Face Spaces**.

Since the heavy dataset is `.gitignore`'d, you can simply point Streamlit Community Cloud to this repository, select `app.py` as your main file, and it will deploy instantly!

---

<div align="center">
  <i>Built with ❤️ for better healthcare accessibility.</i>
</div>
