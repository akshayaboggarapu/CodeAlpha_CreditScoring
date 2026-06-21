# Credit Scoring Model — CodeAlpha Internship Task 1

## Overview
Predicts whether a customer will default on credit card payment using machine learning classification algorithms.

## Dataset
- **Source**: UCI Credit Card Default Dataset (Kaggle)
- **Size**: 30,000 customers, 23 features
- **Target**: `default.payment.next.month` (1 = default, 0 = no default)

## Models Trained
| Model | Accuracy | ROC-AUC |
|-------|----------|---------|
| Logistic Regression | ~81% | ~0.76 |
| Decision Tree | ~79% | ~0.68 |
| **Random Forest** | **~82%** | **~0.78** |

## Key Features
- Full EDA with correlation heatmap and distribution plots
- 3 models trained and compared
- ROC-AUC curves, confusion matrix, classification report
- Feature importance visualization
- Interactive Streamlit web app for live prediction

## How to Run

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Download dataset
Download `UCI_Credit_Card.csv` from:
https://www.kaggle.com/datasets/uciml/default-of-credit-card-clients-dataset

Place it in this folder.

### 3. Train the model
```bash
python credit_scoring.py
```

### 4. Run the web app
```bash
streamlit run app.py
```

## Project Structure
```
CodeAlpha_CreditScoring/
├── credit_scoring.py      # Main training script
├── app.py                 # Streamlit web app
├── README.md
├── requirements.txt
├── UCI_Credit_Card.csv    # Dataset (download separately)
├── credit_model.pkl       # Saved model (generated after training)
├── scaler.pkl             # Saved scaler
├── eda_analysis.png       # EDA plots
├── model_evaluation.png   # ROC curves & confusion matrix
└── feature_importance.png # Feature importance chart
```

