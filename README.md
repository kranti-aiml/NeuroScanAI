<div align="center">

# 🧠 NeuroScan AI

**Turning Brain MRI Images into AI-Assisted Insights**

[![Live Demo](https://img.shields.io/badge/🚀_Live_Demo-Open_App-FF4B4B?style=for-the-badge)](https://neuroscan-ai-kranti.streamlit.app)

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![Test Accuracy](https://img.shields.io/badge/Test_Accuracy-94.9%25-brightgreen)

</div>

> ⚠️ **Educational and research prototype, not a medical diagnostic device.** Do not use it to make treatment decisions.

![NeuroScan AI screenshot](screenshot.png)

## ✨ Features
- 🔍 Classifies MRI images as **Glioma, Meningioma, Pituitary Tumor or No Tumor**
- 🔥 **Grad-CAM heatmap** shows which regions influenced the prediction
- 📊 Confidence score for every class
- 📄 Downloadable **PDF report**

## 📄 Sample report
[View a sample PDF report](sample_report.pdf)

## ⚙️ How it works
```mermaid
flowchart LR
    A[Upload MRI] --> B[Resize and normalize] --> C[EfficientNet-B0] --> D[Prediction] --> E[Grad-CAM] --> F[PDF report]
```

## 📈 Results
Tested on **1,600 images** that were not used for training.

| Class | Precision | Recall | F1-score |
|---|---|---|---|
| Glioma | 100.0% | 82.0% | 90.1% |
| Meningioma | 88.7% | 98.3% | 93.2% |
| Pituitary | 99.0% | 99.5% | 99.3% |
| No Tumor | 93.7% | 100.0% | 96.7% |
| **Overall accuracy** | | | **94.9%** |

<div align="center">
<img src="confusion_matrix.png" alt="Confusion matrix" width="550">
</div>

## 🚀 Run locally
```bash
git clone https://github.com/kranti-aiml/NeuroScanAI.git
cd NeuroScanAI
pip install -r requirements.txt
streamlit run app.py
```
The trained model is included, so no training is needed.

## 🏋️ Train it yourself
Download the [Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset) by Masoud Nickparvar and place `Training` and `Testing` inside `data/`.
```bash
python train.py --data data
python evaluate.py --data data
```

## 📁 Project structure
| File | Purpose |
|---|---|
| `app.py` | Web interface |
| `model.py` | Network and preprocessing |
| `train.py` / `evaluate.py` | Training and testing |
| `gradcam.py` | Explainability |
| `report.py` | PDF report |
| `weights/classifier.pt` | Trained model |

## 🚧 Limitations
- Misses 18% of gliomas in the test set.
- Poor generalization to images from other sources, such as internet images and screenshots.
- Confidence is not a calibrated probability of being correct.
- No patient IDs in the dataset, so related slices may be shared between splits.
- Not clinically validated. Grad-CAM does not outline the tumor.

## 🔮 Future work
- Tumor segmentation with U-Net on the BraTS dataset
- Training and testing on data from multiple sources
- 3D MRI analysis and more tumor categories

## 👩‍💻 Author
**Kranti Nikam** · [GitHub](https://github.com/kranti-aiml)