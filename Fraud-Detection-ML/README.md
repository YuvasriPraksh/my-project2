# Fraud Detection in Financial Transactions 🕵️‍♂️💸

## 🎯 Project Overview
This project involves developing a complete machine learning system to detect fraudulent transactions. Fraudulent transactions are extreme minority cases compared to normal operations, so this project effectively utilizes classification algorithms alongside anomaly detection techniques and advanced class imbalance handling (SMOTE).

## 📊 Dataset Explanation
We use a highly imbalanced dataset (the well-known Kaggle Credit Card Fraud dataset) where the absolute majority of transactions are "Safe" (99.8%) and a tiny fraction are "Fraudulent" (~0.17%). 

- **Time**: Number of seconds elapsed between the transaction and the first record.
- **Amount**: The transaction total amount.
- **V1 - V28**: 28 anonymized numerical features extracted via PCA for user privacy.
- **Class**: The target variable (`0` = Safe, `1` = Fraud).

## 🛑 Problem Statement
If a model trains on highly imbalanced data without intervention, it will aggressively predict `Class 0` (Safe) for all samples, achieving over 99.8% accuracy but entirely missing the fraud cases. 

Our goal is to **maximize Recall** (minimizing False Negatives) to capture as many fraudulent transactions as possible without raising excessive false alarms (balancing Precision).

## ⚙️ ML Pipeline
1. **Data Understanding**: Basic dataset exploration and schema understanding.
2. **Exploratory Data Analysis (EDA)**: Visualizing temporal behavior and amount distribution.
3. **Data Preprocessing**:
   - `StandardScaler` for `Time` and `Amount` features.
   - `SMOTE` (Synthetic Minority Over-sampling Technique) to effectively balance training sets.
4. **Model Building**:
   - Logistic Regression (Baseline)
   - Random Forest (Main Classification Model)
   - Isolation Forest (Unsupervised Anomaly Detection)
5. **Evaluation**: Utilizing ROC Curve, Confusion Matrix, and emphasizing Precision-Recall trade-offs.
6. **Feature Importance Analysis**.
7. **Business & Operations logic simulated integration**.

## 📈 Model Results
*(Run the notebook to generate real-time metrics, typically achieving)*:
- Random Forest showcases excellent structural capabilities in detecting complex correlations, minimizing false positives while securing a high recall rate compared to the Logistic Baseline.
- Isolation Forest successfully manages outliers when no ground-truth label can be trusted.

## 🌟 Key Insights
- Fraudulent transactions typically have lower sums compared to normal operations.
- They lack the typical "time of day" cyclical variance seen in normal purchases (fraudsters don't sleep).
- The anonymized features V14, V12, and V17 are historically crucial for negative correlations in spotting deceit.

## 🚀 Future Improvements
- Parameter Tuning with GridSearchCV on Random Forest for maximized optimization.
- Add an API using FastAPI or Flask to turn the `/models/best_model.pkl` file into an endpoint.
- Compare SMOTE against ADASYN or purely under-sampling techniques.

## 🛠️ Tech Stack
- **Python** (Pandas, NumPy)
- **Visualization**: Seaborn, Matplotlib
- **Machine Learning**: Scikit-learn
- **Data Balancing**: Imbalanced-learn (SMOTE)

## 💻 Getting Started
1. Run `pip install -r requirements.txt`
2. Open `notebook/fraud_detection.ipynb` in your Jupyter environment.
3. Run all cells from top to bottom.
