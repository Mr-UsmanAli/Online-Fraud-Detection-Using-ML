# 💳 Online Payments Fraud Detection

<p>
  <img src="https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/PyCaret-2.3-FF6F00" alt="PyCaret">
  <img src="https://img.shields.io/badge/Streamlit-app-FF4B4B?logo=streamlit&logoColor=white" alt="Streamlit">
  <img src="https://img.shields.io/badge/Model-Random%20Forest-16a34a" alt="Model">
</p>

A machine learning system that flags fraudulent online payment transactions, with a **Streamlit** web app for live predictions.

Final-year project, Virtual University of Pakistan · Supervisor: Dr. Mushtaq Hussain

<p align="center"><img src="Financial-fraud-detection-using-Machine-Learning-and-Artificial-Intelligence.jpg" width="600" alt="Fraud detection"></p>

## Problem

Fraud is a major risk for online payment systems. The goal is to predict whether a transaction (`isFraud`) is fraudulent from four features: transaction `type`, `amount`, `oldbalanceOrg` and `newbalanceOrig`.

**Data:** [Synthetic Financial Datasets for Fraud Detection (PaySim)](https://www.kaggle.com/datasets/ealaxi/paysim1) on Kaggle, with 6M+ transactions and a strong class imbalance.

## Pipeline

1. **Exploratory analysis:** transaction-type distribution, fraud share, correlations
2. **Pre-processing:** drop ID/leakage columns, encode `type`, z-score normalisation
3. **Feature selection:** done automatically by PyCaret
4. **Model selection:** `compare_models()` across 15+ classifiers on a 70/30 train/test split
5. **Evaluation:** confusion matrix, precision, recall, F1
6. **Deployment:** Streamlit app (`app.py`) with a Heroku-style `Procfile`

## Results (held-out test set, Random Forest)

| Accuracy | AUC | Recall | Precision | F1 |
|:---:|:---:|:---:|:---:|:---:|
| 0.9996 | 0.987 | 0.775 | 0.869 | 0.819 |

> Fraud is under 0.2% of all transactions, so **recall, precision and F1** are the meaningful numbers here. Accuracy alone is misleading.

## Run it

```bash
git clone https://github.com/Mr-UsmanAli/Online-Fraud-Detection-Using-ML.git
cd Online-Fraud-Detection-Using-ML
pip install -r requirements.txt
streamlit run app.py
```

The trained model `rfmodel.pkl` is included. To retrain, open `Training_Notebook.ipynb` (made for Google Colab) and point it at the Kaggle CSV.

## Repository structure

```
├── app.py                  # Streamlit web app
├── Training_Notebook.ipynb # EDA, training, evaluation
├── rfmodel.pkl             # trained PyCaret pipeline
├── requirements.txt
├── Procfile / setup.sh     # deployment config
```
