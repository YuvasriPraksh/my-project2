🟥 Fraud Detection in Financial Transactions
📌 Project Overview

This project focuses on detecting fraudulent financial transactions using machine learning techniques. Fraud detection is a critical task in the financial industry due to the high risk of financial loss. The model aims to identify suspicious transactions by analyzing patterns in transaction data.

🎯 Objective

Detect fraudulent transactions accurately

Handle highly imbalanced data

Minimize false negatives (missing fraud cases)

Provide insights into fraud patterns

📊 Dataset

Dataset: Credit Card Fraud Detection Dataset

Features:

V1–V28 (anonymized features)

Time

Amount

Class (Target variable)

0 → Normal transaction

1 → Fraudulent transaction

⚙️ Technologies Used

Python

Pandas, NumPy

Matplotlib, Seaborn

Scikit-learn

Imbalanced-learn (SMOTE)

🔄 Machine Learning Workflow
1. Data Understanding

Loaded dataset and explored structure

Checked class distribution (high imbalance)

2. Exploratory Data Analysis (EDA)

Fraud vs Non-Fraud distribution

Transaction amount analysis

Time-based fraud patterns

Correlation heatmap

3. Data Preprocessing

Feature scaling using StandardScaler

Handling class imbalance using SMOTE

Train-test split (80-20)

🤖 Models Used

Logistic Regression

Random Forest

Isolation Forest (Anomaly Detection)

📈 Model Evaluation

Evaluation metrics used:

Accuracy

Precision

Recall (very important for fraud detection)

F1 Score

ROC-AUC

🔍 Why Recall is Important?

In fraud detection, missing a fraudulent transaction is more critical than incorrectly flagging a normal transaction. Therefore, recall is a key metric.

📊 Results

Random Forest performed best among classification models

Isolation Forest helped in detecting anomalies

Improved detection of fraud cases after handling class imbalance

🚨 Fraud Detection Logic

Model predicts whether a transaction is:

⚠ Fraudulent

✅ Legitimate

💡 Key Insights

Fraud transactions are rare but high-risk

Certain features strongly influence fraud detection

Handling imbalance significantly improves performance
