# NeuroScan AI
**Live demo:** https://neuroscan-ai-kranti.streamlit.app

Brain MRI classification (Glioma, Meningioma, Pituitary, No Tumor) with Grad-CAM and PDF reports.

**Educational and research prototype. Not a medical diagnostic device.**

## Flow
Upload -> Preprocess (224x224, normalize) -> EfficientNet-B0 -> Prediction -> Grad-CAM -> PDF report

## Setup
    python -m venv venv
    venv\Scripts\activate          # Windows  (Mac/Linux: source venv/bin/activate)
    pip install -r requirements.txt

## Dataset
Download https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset and extract:

    data/Training/{glioma,meningioma,notumor,pituitary}/
    data/Testing/{glioma,meningioma,notumor,pituitary}/

## Run
    python train.py --data data      # creates weights/classifier.pt
    python evaluate.py --data data   # metrics + confusion_matrix.png
    streamlit run app.py

## Train on Google Colab (free GPU)
Upload the project and dataset, select a GPU runtime, run `!pip install -r requirements.txt`
and `!python train.py --data data`, then download `weights/classifier.pt` into your local `weights/` folder.

## Files
- model.py: network and preprocessing
- train.py / evaluate.py: training and testing
- gradcam.py: explainability
- report.py: PDF report
- app.py: web interface

## Results (1,600 test images)
Accuracy: 94.9%

Recall: Glioma 82.0%, Meningioma 98.3%, Pituitary 99.5%, No Tumor 100%

The model still misses 18% of gliomas and can be unreliable on screenshots or web images.

![Confusion matrix](confusion_matrix.png)

## Limitations
- Softmax confidence is not a calibrated probability of being correct.
- The dataset has no patient IDs, so similar slices may appear in several splits and inflate scores.
- Not clinically validated. Grad-CAM does not outline the tumor.

## Future work
U-Net segmentation on BraTS (the Kaggle data has no masks), 3D MRI, more categories, independent test data.
