import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve

# Set high-quality styling for the web dashboard!
st.set_page_config(page_title="Fraud Detection AI", layout="wide", page_icon="💸")

st.title("💸 AI Fraud Detection in Financial Transactions")
st.markdown("A complete end-to-end Machine Learning Dashboard evaluating heavy class imbalance.")

# Cache the dataset and train process so it runs rapidly!
@st.cache_resource
def load_and_train_model():
    # Load from public Kaggle backup
    url = "https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv"
    df = pd.read_csv(url)
    
    # We balance the app UI by grabbing all frauds, and a sample of safe.
    fraud_df = df[df['Class'] == 1]
    safe_df = df[df['Class'] == 0].sample(n=len(fraud_df)*5, random_state=42)
    df_mini = pd.concat([fraud_df, safe_df])
    
    X = df_mini.drop('Class', axis=1)
    y = df_mini['Class']
    
    # Simple Train-Test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Train robust Random Forest algorithm right on initialization!
    rf = RandomForestClassifier(n_estimators=30, max_depth=5, random_state=42)
    rf.fit(X_train, y_train)
    
    y_pred = rf.predict(X_test)
    y_prob = rf.predict_proba(X_test)[:, 1]
    
    return df, df_mini, rf, X_test, y_test, y_pred, y_prob

with st.spinner("Downloading Dataset & Training Model Architecture... (please hold 5 seconds!)"):
    df, df_mini, rf_model, X_test, y_test, y_pred, y_prob = load_and_train_model()

# Create a sleek left navigation bar
menu = st.sidebar.radio("Dashboard Overview:", 
                        ["1. Data Overview & Analysis", 
                         "2. Machine Learning Evaluation", 
                         "3. AI Alert Simulator"])

st.sidebar.markdown("---")
st.sidebar.success("✅ Engine Trained & Active")

if menu == "1. Data Overview & Analysis":
    st.header("📊 Exploratory Data Analysis (EDA)")
    st.write(f"Properly ingested **{len(df):,}** real Credit Card transactions.")
    
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Massive Class Imbalance")
        fig, ax = plt.subplots(figsize=(6,4))
        sns.countplot(x='Class', data=df, palette=['#4CAF50', '#F44336'])
        plt.yscale('log')
        plt.title('Safe vs Fraud (Log Scale Applied)')
        st.pyplot(fig)
    
    with col2:
        st.subheader("Transaction Distrubution (Fraud Only)")
        fig, ax = plt.subplots(figsize=(6,4))
        sns.histplot(df[df['Class'] == 1]['Amount'], bins=30, color='#F44336')
        plt.title('Total Density of Fraud Amounts')
        st.pyplot(fig)

elif menu == "2. Machine Learning Evaluation":
    st.header("🤖 Model Performance Matrices")
    
    st.markdown("We sampled the dataset securely into a robust **Random Forest** model capable of identifying non-linear patterns. Here are its exact predictive results:")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Confusion Matrix")
        fig, ax = plt.subplots(figsize=(5,4))
        cm = confusion_matrix(y_test, y_pred)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Safe', 'Fraud'], yticklabels=['Safe', 'Fraud'])
        st.pyplot(fig)
        
    with col2:
        st.subheader("ROC-AUC Evaluation Curve")
        fig, ax = plt.subplots(figsize=(5,4))
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC Area (AUC = {roc_auc_score(y_test, y_prob):.3f})')
        plt.plot([0,1],[0,1], color='navy', linestyle='--')
        plt.legend(loc="lower right")
        st.pyplot(fig)

elif menu == "3. AI Alert Simulator":
    st.header("🚨 Live Fraud Prevention API Engine")
    st.markdown("Select a real, withheld test transaction payload and feed it live through our AI to see if the bank rejects it.")
    
    st.write("---")
    
    test_type = st.radio("Pick a transaction profile to drop into the system:", ["Simulate a known FRAUD payload", "Simulate a known SAFE payload"])
    
    if st.button("Send API Transaction -> Evaluator"):
        import time
        with st.spinner("Processing API Socket against Engine..."):
            time.sleep(1) # Fake server delay
            
            if "FRAUD" in test_type:
                idx = X_test[y_test == 1].index[0]
                sim_data = X_test.loc[idx]
            else:
                idx = X_test[y_test == 0].index[0]
                sim_data = X_test.loc[idx]
                
            prediction = rf_model.predict([sim_data])[0]
            
            st.write("### Incoming Transaction Payload Data:")
            st.json(sim_data.to_dict())
            
            st.write("### 🔥 AI Engine Verdict:")
            if prediction == 1:
                st.error("🚨 ⚠️ EXTREME RISK: Fraud Detected! Transaction Blocked instantly, protecting customer funds.")
            else:
                st.success("✅ Transaction Safe. Cleared and Processed Successfully.")
