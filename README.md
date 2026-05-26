# 🛡️ AI-Powered Financial Fraud Detection System

An end-to-end **Machine Learning-based Financial Fraud Detection System** designed to identify fraudulent financial transactions in real-time using advanced ML algorithms, explainable AI, REST APIs, and interactive dashboards.

The project demonstrates a production-style ML workflow including:

- Data preprocessing
- Feature engineering
- Model training & comparison
- Fraud risk analysis
- Explainable AI using SHAP
- FastAPI backend deployment
- Streamlit visualization dashboard
- MongoDB database integration

---

# 🚀 Features

✅ Real-time Fraud Detection  
✅ Batch Transaction Prediction  
✅ Interactive Streamlit Dashboard  
✅ FastAPI REST API Backend  
✅ MongoDB Integration  
✅ XGBoost + Random Forest Model Comparison  
✅ SHAP Explainability Integration  
✅ Fraud Risk Level Detection  
✅ Analytics & Visualization Dashboard  
✅ Threshold-based Prediction Tuning  
✅ Feature Scaling & SMOTE Balancing  
✅ Production-ready Modular Architecture  

---

# 🧠 Machine Learning Pipeline

The project follows a complete Machine Learning workflow:

## 1️⃣ Data Collection
- Financial transaction dataset stored in MongoDB

## 2️⃣ Data Preprocessing
- Missing value handling
- Feature scaling using StandardScaler
- Target separation
- Data balancing using SMOTE

## 3️⃣ Model Training

### Models Used
- XGBoost Classifier
- Random Forest Classifier

## 4️⃣ Model Evaluation

### Evaluation Metrics
- Accuracy
- Precision
- Recall
- F1 Score
- ROC-AUC Score

## 5️⃣ Explainable AI
- SHAP values for feature importance
- Model interpretation and transparency

## 6️⃣ Deployment
- Backend using FastAPI
- Frontend dashboard using Streamlit

---

# 🛠️ Tech Stack

## Machine Learning
- Python
- Scikit-learn
- XGBoost
- SHAP
- Imbalanced-learn (SMOTE)

## Backend
- FastAPI
- Uvicorn

## Frontend
- Streamlit
- Plotly

## Database
- MongoDB

## Data Processing & Visualization
- Pandas
- NumPy
- Matplotlib
- Plotly

---
## Dataset

The dataset file is excluded from GitHub because of GitHub file size limits.

You can place your dataset manually inside:

```bash
dataset/data.csv

# 📁 Project Structure

```bash
financial_ML/
│
├── api/
│   └── app.py
│
├── frontend/
│   └── app.py
│
├── models/
│   ├── model.pkl
│   ├── scaler.pkl
│   └── comparison_results.txt
│
├── training/
│   ├── train_model.py
│   └── compare_models.py
│
├── dataset/
│
├── requirements.txt
│
└── README.md
