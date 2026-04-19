# 🛡️ FraudShield: Machine Learning Credit Card Fraud Detection Pipeline

**[🔴 Live App Demo Available Here](https://fraudshield-cj87tvlkhjihoj3cwh4wag.streamlit.app/)**

An advanced, production-ready machine learning pipeline for credit card fraud detection. This project demonstrates industry best practices for handling **extreme class imbalance** (0.17% fraud) and goes beyond standard metrics by focusing heavily on **Business Financial impact and Threshold Optimization**.

This project features a meticulously designed, interactive **Streamlit Dashboard** that visualizes data topologies, translates ML metrics (Precision/Recall) into actionable corporate ROI, and simulates live inference against transaction payloads.

## 🚀 Key Highlights
- **Stunning Fintech Dashboard:** A fully interactive, responsive light-mode Streamlit UI built with DM Sans for a premium enterprise feel.
- **Deep Exploratory Data Analysis:** Analyzes time-based anomalies, correlation matrices, and distribution disparities.
- **Advanced Preprocessing Pipeline:** Uses `RobustScaler` mapped dynamically to transaction amounts and time vectors, preventing data leakage through rigorous splitting *prior* to oversampling.
- **Synthesised Balancing:** Deploys **SMOTE** (Synthetic Minority Over-sampling Technique) to algorithmically re-balance the 99.83% legitimate vs 0.17% fraudulent transaction volume.
- **Multi-Model Inference:** Benchmarks Baseline Logistic Regression, Random Forests, and heavily-tuned **XGBoost classifiers**.
- **Forensic Evaluation Metrics:** Ignores accuracy (the "Accuracy Trap") in favor of Precision, Recall, F1-Score, and ROC-AUC for rigorous algorithmic accountability.
- **Business Impact Simulator:** Quantifies the precise monetary threshold between the friction of false-positives and the liability of false-negatives, optimizing the decision boundary to save businesses millions per batch.

## 📂 Project Structure
```text
credit-card-fraud-detection/
│
├── notebooks/
│   ├── 00_complete_project.ipynb  ← The master end-to-end ML notebook
│   └── (01-04 breakdown files)    ← Modularized step-by-step notebooks
│
├── models/                        ← Trained algorithms and scaler .pkl artifacts
├── data_prepared/                 ← Checkpointed SMOTE training tensors
│
├── app.py                         ← The active Streamlit Inference Dashboard
├── download_creditcard.py         ← Automated Kaggle dataset fetching tool
├── requirements.txt               ← Python dependencies
└── .gitignore                     ← Prevents GitHub upload of massive files
```

## 🛠️ Quickstart Guide

1. **Install Dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Download the Dataset:** 
   Execute the fetch tool to grab the massive Kaggle dataset (or manually download and place `creditcard.csv` in the root directory):
   ```bash
   python download_creditcard.py
   ```

3. **Train the Engine:** 
   Execute `notebooks/00_complete_project.ipynb` sequentially to reproduce the exploratory data visualizations, run the SMOTE interpolations, and generate the model `.pkl` files in the `models/` directory.

4. **Launch the Dashboard:**
   ```bash
   streamlit run app.py
   ```
   Navigate to `localhost:8501` to use the interactive FraudShield platform!

***
*Built for the Advanced Portfolio | Data Science & Agentic AI Defense Frameworks*
