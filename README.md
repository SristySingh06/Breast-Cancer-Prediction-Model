# 🎗️ Breast Cancer Prediction Using Machine Learning

## 📌 Project Overview

This project focuses on predicting whether a breast tumor is **Benign** (non cancerous) or **Malignant** (cancer) using Machine Learning classification techniques.

The project uses the **Breast Cancer Wisconsin (Diagnostic) Dataset** and compares two machine learning approaches:

- Logistic Regression
- Artificial Neural Network (ANN) using Scikit-learn's MLPClassifier

The models are evaluated using multiple performance metrics, including:

- Accuracy
- Precision
- Recall
- F1 Score
- ROC-AUC

The project also includes 
- cross-validation, 
- hyperparameter tuning, 
- model comparison, and 
- a Streamlit web application for making predictions.

> ⚠️ **Disclaimer:** This project is developed for educational and research purposes only. It is not a medical diagnostic tool and should not be used for actual medical diagnosis or treatment decisions.

---

## 🎯 Objectives

The main objectives of this project are:

1. Analyze the Breast Cancer Wisconsin Diagnostic Dataset.
2. Perform data preprocessing and exploratory data analysis.
3. Train a Logistic Regression classification model.
4. Train an Artificial Neural Network (ANN) using MLPClassifier.
5. Evaluate both models using multiple classification metrics.
6. Perform cross-validation to evaluate model stability.
7. Perform hyperparameter tuning to improve model performance.
8. Compare baseline and tuned models.
9. Analyze false negatives and model performance.
10. Save the trained model and scaler using Joblib.
11. Build an interactive Streamlit application for prediction.

---

## 📊 Dataset

The project uses the **Breast Cancer Wisconsin (Diagnostic) Dataset**.

The dataset contains measurements calculated from digitized images of breast mass cell nuclei.

The model uses 30 numerical features related to tumor characteristics.

### Feature Categories

The features are divided into three groups:

- Mean features
- Standard Error (SE) features
- Worst features

### Examples of Features

- Radius
- Texture
- Perimeter
- Area
- Smoothness
- Compactness
- Concavity
- Concave Points
- Symmetry
- Fractal Dimension

Each measurement is available as:

- Mean
- Standard Error
- Worst

The target variable is:

- `0` → Benign
- `1` → Malignant

The `id` column is not used for model training because it is only an identifier.

---

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib
- Streamlit

---

## 🤖 Machine Learning Models

### 1. Logistic Regression

Logistic Regression was used as a baseline classification model.

It provides a simple and interpretable approach for binary classification.

### 2. Artificial Neural Network

An Artificial Neural Network was implemented using:

```python
MLPClassifier
