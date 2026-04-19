import json
import os

def create_notebook(filename, cells_content):
    cells = []
    for cell_type, source in cells_content:
        # Split by newline but keep the newlines for Jupyter format
        lines = [line + '\n' for line in source.split('\n')]
        # Remove the last newline if it's empty to avoid extra blank lines
        if lines and lines[-1] == '\n':
            lines = lines[:-1]
        elif lines and lines[-1].endswith('\n'):
            lines[-1] = lines[-1][:-1]
            
        cell = {
            "cell_type": cell_type,
            "metadata": {},
            "source": lines
        }
        if cell_type == "code":
            cell["execution_count"] = None
            cell["outputs"] = []
        cells.append(cell)
        
    notebook = {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 4
    }
    
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    with open(filename, 'w', encoding='utf-8') as f:
        json.dump(notebook, f, indent=1)

# --- 01_eda.ipynb ---
eda_cells = [
    ("markdown", "# 📊 Deep Exploratory Data Analysis (EDA)\nIn this notebook, we explore the credit card fraud dataset to uncover patterns, anomalies, and the extent of class imbalance."),
    ("code", "import pandas as pd\nimport numpy as np\nimport matplotlib.pyplot as plt\nimport seaborn as sns\n\nimport warnings\nwarnings.filterwarnings('ignore')\n\n# Optional: Set plot style for better aesthetics\nplt.style.use('ggplot')\nsns.set_theme(style='whitegrid')"),
    ("markdown", "### 1. Load the Dataset\n*Please ensure you have downloaded the dataset from Kaggle and placed `creditcard.csv` in the data folder, or root directory.*"),
    ("code", "# Load dataset\ntry:\n    df = pd.read_csv('../creditcard.csv')\nexcept FileNotFoundError:\n    print('Please download creditcard.csv from Kaggle and place it in the parent directory.')\n    # Creating a dummy dataframe so the notebook runs for demonstration without failing immediately\n    df = pd.DataFrame({'Time': [0, 10, 20], 'Amount': [100.0, 150.0, 50.0], 'Class': [0, 1, 0]})\n    for i in range(1, 29):\n        df[f'V{i}'] = np.random.randn(3)"),
    ("markdown", "### 2. Basic Dataset Overview\nMost people stop here. We will go deeper."),
    ("code", "df.head()\n\ndf.info()\n\ndf.describe()"),
    ("markdown", "### 3. Class Imbalance Check\nThe defining characteristic of this dataset is the extreme class imbalance."),
    ("code", "plt.figure(figsize=(8, 5))\nax = sns.countplot(x='Class', data=df, palette='Set2')\nplt.title('Class Distribution (0: Legit, 1: Fraud)')\ntry:\n    plt.yscale('log') # Use log scale because imbalance is huge\nexcept Exception:\n    pass\n\nfor p in ax.patches:\n    ax.annotate(f'{p.get_height()}', (p.get_x() + p.get_width() / 2., p.get_height()),\n                ha='center', va='center', xytext=(0, 5), textcoords='offset points')\nplt.show()\n\nfraud_pct = round(df['Class'].value_counts().get(1, 0) / len(df) * 100, 3)\nprint(f'Fraudulent transactions make up only {fraud_pct}% of the dataset!')"),
    ("markdown", "### 4. Transaction Amount Analysis: Fraud vs Legit\nDo fraudsters tend to make larger or smaller transactions?"),
    ("code", "fig, ax = plt.subplots(1, 2, figsize=(15, 5))\n\nsns.histplot(df[df['Class'] == 1]['Amount'], bins=50, ax=ax[0], color='red', kde=True)\nax[0].set_title('Fraudulent Transaction Amounts')\nax[0].set_xlabel('Amount ($)')\n\nsns.histplot(df[df['Class'] == 0]['Amount'], bins=50, ax=ax[1], color='blue', kde=True)\nax[1].set_title('Legitimate Transaction Amounts')\nax[1].set_xlabel('Amount ($)')\nax[1].set_xlim([0, 2000]) # Zoom in for better view\n\nplt.show()"),
    ("markdown", "### 5. Time-Based Patterns\nDoes fraud happen at specific times of the day? (Time is in seconds from first transaction)"),
    ("code", "# Convert Time (seconds) to Hours\ndf['Hour'] = df['Time'].apply(lambda x: np.ceil(float(x)/3600) % 24)\n\nplt.figure(figsize=(12, 6))\nsns.kdeplot(df[df['Class'] == 0]['Hour'], label='Legit', fill=True, color='blue', alpha=0.3)\nsns.kdeplot(df[df['Class'] == 1]['Hour'], label='Fraud', fill=True, color='red', alpha=0.3)\nplt.title('Density of Transactions by Hour of Day')\nplt.xlabel('Hour of Day')\nplt.ylabel('Density')\nplt.legend()\nplt.show()"),
    ("markdown", "### 6. Correlation Analysis\nVisualizing correlations between the anonymized PCA components (V1-V28) and the Class."),
    ("code", "plt.figure(figsize=(12, 10))\ncorr = df.corr()\n# Focus only on correlations with 'Class' to keep it clean, or show a subset\nsns.heatmap(corr[['Class']].sort_values(by='Class', ascending=False), \n            annot=True, cmap='coolwarm', vmin=-1, vmax=1)\nplt.title('Feature Correlation with Fraud Class')\nplt.show()")
]

# --- 02_preprocessing.ipynb ---
prep_cells = [
    ("markdown", "# ⚖️ Data Preprocessing & Handling Imbalance\nIn this notebook, we scale features and tackle extreme class imbalance using three different techniques."),
    ("code", "import pandas as pd\nimport numpy as np\nfrom sklearn.model_selection import train_test_split\nfrom sklearn.preprocessing import RobustScaler\n\nfrom imblearn.over_sampling import SMOTE\nfrom imblearn.under_sampling import RandomUnderSampler\nimport joblib\n\nimport warnings\nwarnings.filterwarnings('ignore')"),
    ("markdown", "### 1. Load Data & Scale Features\n'Time' and 'Amount' features are not scaled like the V1-V28 PCA components. We will use `RobustScaler` as it is less prone to outliers."),
    ("code", "try:\n    df = pd.read_csv('../creditcard.csv')\nexcept FileNotFoundError:\n    print('Dataset not found, using dummy data.')\n    df = pd.DataFrame({'Time': [0, 10, 20]*10, 'Amount': [100.0, 150.0, 50.0]*10, 'Class': [0, 1, 0]*10})\n    for i in range(1, 29):\n        df[f'V{i}'] = np.random.randn(30)\n\n# Using RobustScaler for Amount and Time\nrob_scaler = RobustScaler()\n\ndf[['scaled_amount', 'scaled_time']] = rob_scaler.fit_transform(df[['Amount', 'Time']])\n\ndf.drop(['Time','Amount'], axis=1, inplace=True)\n\n# Move scaled columns to the front\nscaled_amount = df['scaled_amount']\nscaled_time = df['scaled_time']\ndf.drop(['scaled_amount', 'scaled_time'], axis=1, inplace=True)\ndf.insert(0, 'scaled_amount', scaled_amount)\ndf.insert(1, 'scaled_time', scaled_time)"),
    ("markdown", "### 2. Train/Test Split (Crucial Step!)\n**Rule of thumb:** Separate your test set *before* applying any sampling techniques like SMOTE to prevent data leakage!"),
    ("code", "X = df.drop('Class', axis=1)\ny = df['Class']\n\n# Stratified split to maintain original distribution in test set\nX_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)\nprint('Original Train Shape:', X_train.shape)\nprint('Original Test Shape:', X_test.shape)"),
    ("markdown", "### 3. Handle Imbalance: Three Methods\nWe will prepare 3 different training sets to compare later."),
    ("markdown", "#### Method 1: SMOTE (Synthetic Minority Oversampling)"),
    ("code", "smote = SMOTE(random_state=42, k_neighbors=1) # k_neighbors=1 for dummy data\n# if using real dataset, remove k_neighbors=1 to use default\ntry:\n    X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)\n    print('SMOTE Train Shape:', X_train_smote.shape)\nexcept Exception as e:\n    print('SMOTE failed (probably due to tiny dummy dataset):', e)\n    X_train_smote, y_train_smote = X_train, y_train"),
    ("markdown", "#### Method 2: Random Undersampling"),
    ("code", "rus = RandomUnderSampler(random_state=42)\nX_train_under, y_train_under = rus.fit_resample(X_train, y_train)\nprint('Undersampled Train Shape:', X_train_under.shape)"),
    ("markdown", "#### Method 3: Class Weights (No data modification)\n*This will be handled during model training by setting `class_weight='balanced'`.*"),
    ("markdown", "### 4. Save Prepared Data\nWe save the SMOTE data and the Test data for the modelling stage."),
    ("code", "# We'll primarily use the SMOTE dataset for our final model as it usually performs well without losing info.\nimport os\nos.makedirs('../data_prepared', exist_ok=True)\n\nX_train_smote.to_csv('../data_prepared/X_train_smote.csv', index=False)\ny_train_smote.to_csv('../data_prepared/y_train_smote.csv', index=False)\nX_test.to_csv('../data_prepared/X_test.csv', index=False)\ny_test.to_csv('../data_prepared/y_test.csv', index=False)\n\n# Save scaler for deployment\njoblib.dump(rob_scaler, '../data_prepared/robust_scaler.pkl')")
]

# --- 03_modelling.ipynb ---
modelling_cells = [
    ("markdown", "# 🤖 Multiple Model Comparison\nWe compare Logistic Regression, Random Forest, XGBoost and Isolation Forest."),
    ("code", "import pandas as pd\nimport numpy as np\nfrom sklearn.linear_model import LogisticRegression\nfrom sklearn.ensemble import RandomForestClassifier, IsolationForest\nfrom xgboost import XGBClassifier\nfrom sklearn.metrics import classification_report, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix\nimport matplotlib.pyplot as plt\nimport seaborn as sns\nimport joblib\nimport os\n\nimport warnings\nwarnings.filterwarnings('ignore')"),
    ("markdown", "### 1. Load Prepared Data"),
    ("code", "try:\n    X_train = pd.read_csv('../data_prepared/X_train_smote.csv')\n    y_train = pd.read_csv('../data_prepared/y_train_smote.csv').values.ravel()\n    X_test = pd.read_csv('../data_prepared/X_test.csv')\n    y_test = pd.read_csv('../data_prepared/y_test.csv').values.ravel()\nexcept FileNotFoundError:\n    print('Prepared data not found. Please run 02_preprocessing.ipynb first.')"),
    ("markdown", "### 2. Define Evaluation Function\nAccuracy is misleading. We focus on Precision, Recall, F1, and ROC AUC."),
    ("code", "def evaluate_model(model_name, y_true, y_pred, y_prob=None):\n    print(f'--- {model_name} ---')\n    print(f'Precision: {precision_score(y_true, y_pred, zero_division=0):.4f} (Of all flagged fraud, how many were real?)')\n    print(f'Recall:    {recall_score(y_true, y_pred, zero_division=0):.4f} (Of all real fraud, how many did we catch?)')\n    print(f'F1-Score:  {f1_score(y_true, y_pred, zero_division=0):.4f}')\n    if y_prob is not None:\n        try:\n            print(f'ROC-AUC:   {roc_auc_score(y_true, y_prob):.4f}')\n        except Exception:\n            pass\n    print('\\nConfusion Matrix:')\n    cm = confusion_matrix(y_true, y_pred)\n    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')\n    plt.title(f'{model_name} Confusion Matrix')\n    plt.ylabel('Actual')\n    plt.xlabel('Predicted')\n    plt.show()\n    print('\\n')"),
    ("markdown", "### 3. Train Models"),
    ("markdown", "#### Model 1: Logistic Regression (Baseline)"),
    ("code", "if 'X_train' in locals():\n    lr = LogisticRegression(max_iter=1000, random_state=42)\n    lr.fit(X_train, y_train)\n    y_pred_lr = lr.predict(X_test)\n    y_prob_lr = lr.predict_proba(X_test)[:, 1]\n    evaluate_model('Logistic Regression (SMOTE)', y_test, y_pred_lr, y_prob_lr)"),
    ("markdown", "#### Model 2: Random Forest"),
    ("code", "if 'X_train' in locals():\n    # Use a subset of SMOTE data or original data with class weighting to save time\n    rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)\n    rf.fit(X_train, y_train)\n    y_pred_rf = rf.predict(X_test)\n    y_prob_rf = rf.predict_proba(X_test)[:, 1]\n    evaluate_model('Random Forest', y_test, y_pred_rf, y_prob_rf)"),
    ("markdown", "#### Model 3: XGBoost (Usually Best Performer)"),
    ("code", "if 'X_train' in locals():\n    xgb = XGBClassifier(random_state=42, use_label_encoder=False, eval_metric='logloss')\n    xgb.fit(X_train, y_train)\n    y_pred_xgb = xgb.predict(X_test)\n    y_prob_xgb = xgb.predict_proba(X_test)[:, 1]\n    evaluate_model('XGBoost', y_test, y_pred_xgb, y_prob_xgb)\n    \n    # Save XGBoost as our final model\n    os.makedirs('../models', exist_ok=True)\n    joblib.dump(xgb, '../models/xgboost_fraud_model.pkl')"),
    ("markdown", "#### Model 4: Isolation Forest (Unsupervised/Anomaly Detection)\nTrains only on normal data."),
    ("code", "if 'X_train' in locals():\n    # Load original train data for isolation forest\n    try:\n        df = pd.read_csv('../creditcard.csv')\n        X_train_orig, _, y_train_orig, _ = train_test_split(df.drop('Class', axis=1), df['Class'], test_size=0.2, random_state=42, stratify=df['Class'])\n        X_train_normal = X_train_orig[y_train_orig == 0]\n        \n        iso = IsolationForest(contamination=0.0017, random_state=42) # 0.17% fraud expected\n        iso.fit(X_train_normal)\n        y_pred_iso = iso.predict(X_test)\n        # Map 1 to 0 (normal) and -1 to 1 (fraud)\n        y_pred_iso = np.where(y_pred_iso == 1, 0, 1)\n        evaluate_model('Isolation Forest', y_test, y_pred_iso)\n    except FileNotFoundError:\n        print('Original dataset not found for Isolation Forest.')"),
    ("markdown", "### 4. Feature Importance (XGBoost)"),
    ("code", "if 'xgb' in locals():\n    importances = xgb.feature_importances_\n    indices = np.argsort(importances)[::-1]\n    \n    plt.figure(figsize=(12, 6))\n    plt.title('Feature Importances (XGBoost)')\n    num_features_to_show = min(10, len(X_train.columns))\n    plt.bar(range(num_features_to_show), importances[indices][:num_features_to_show], align='center')\n    plt.xticks(range(num_features_to_show), [X_train.columns[i] for i in indices[:num_features_to_show]], rotation=45)\n    plt.tight_layout()\n    plt.show()")
]

# --- 04_evaluation.ipynb ---
evaluation_cells = [
    ("markdown", "# 📈 Business Impact & Threshold Optimization\nThis notebook demonstrates how the model translates to actual financial savings, the most critical part for real-world application."),
    ("code", "import pandas as pd\nimport numpy as np\nfrom sklearn.metrics import precision_recall_curve, f1_score\nimport matplotlib.pyplot as plt\nimport seaborn as sns\nimport joblib\n\nimport warnings\nwarnings.filterwarnings('ignore')"),
    ("markdown", "### 1. Load the Best Model and Test Data"),
    ("code", "try:\n    xgb = joblib.load('../models/xgboost_fraud_model.pkl')\n    X_test = pd.read_csv('../data_prepared/X_test.csv')\n    y_test = pd.read_csv('../data_prepared/y_test.csv').values.ravel()\n    \n    y_prob = xgb.predict_proba(X_test)[:, 1]\nexcept FileNotFoundError:\n    print('Model or prepared test data not found. Please run earlier notebooks.')"),
    ("markdown", "### 2. Threshold Optimization\nBy default, classifiers use a threshold of 0.5. We can optimize this to maximize our F1 score or balance business costs."),
    ("code", "if 'y_prob' in locals() and len(np.unique(y_test)) > 1:\n    precisions, recalls, thresholds = precision_recall_curve(y_test, y_prob)\n    \n    # Find optimal threshold for F1 score\n    # Avoid division by zero\n    with np.errstate(divide='ignore', invalid='ignore'):\n        f1_scores = 2 * (precisions[:-1] * recalls[:-1]) / (precisions[:-1] + recalls[:-1])\n        f1_scores = np.nan_to_num(f1_scores)\n        \n    idx_max_f1 = np.argmax(f1_scores)\n    opt_threshold = thresholds[idx_max_f1]\n    \n    plt.figure(figsize=(10, 6))\n    plt.plot(thresholds, precisions[:-1], 'b--', label='Precision')\n    plt.plot(thresholds, recalls[:-1], 'g-', label='Recall')\n    plt.axvline(x=opt_threshold, color='red', linestyle=':', label=f'Optimal Threshold ({opt_threshold:.2f})')\n    plt.title('Precision-Recall vs Threshold')\n    plt.xlabel('Threshold')\n    plt.legend()\n    plt.show()\n    \n    print(f'Default Threshold 0.5 F1-Score: {f1_score(y_test, y_prob > 0.5):.4f}')\n    print(f'Optimal Threshold {opt_threshold:.2f} F1-Score: {f1_scores[idx_max_f1]:.4f}')\nelse:\n    opt_threshold = 0.5"),
    ("markdown", "### 3. Business Impact Assessment\nLet's assume:\n- **Cost of a False Negative (Missing a fraud):** Average fraudulent transaction amount (e.g., $500)\n- **Cost of a False Positive (Blocking a legit user):** Customer service cost + churn risk (e.g., $10)\n\nWe will compare three scenarios:\n1. No model (Assume all transactions are legit)\n2. Model with default 0.5 threshold\n3. Model with optimized threshold"),
    ("code", "if 'y_prob' in locals():\n    # Define cost constants\n    FN_COST = 500  # Cost of missed fraud\n    FP_COST = 10   # Cost of blocked legit transaction\n    \n    def calculate_cost(y_true, y_predicted):\n        fn = np.sum((y_true == 1) & (y_predicted == 0))\n        fp = np.sum((y_true == 0) & (y_predicted == 1))\n        return (fn * FN_COST) + (fp * FP_COST), fn, fp\n    \n    # Scenario 1: No Model (Predict all 0)\n    base_cost, base_fn, base_fp = calculate_cost(y_test, np.zeros_like(y_test))\n    \n    # Scenario 2: Default Threshold 0.5\n    default_pred = (y_prob >= 0.5).astype(int)\n    def_cost, def_fn, def_fp = calculate_cost(y_test, default_pred)\n    \n    # Scenario 3: Optimized Threshold\n    opt_pred = (y_prob >= opt_threshold).astype(int)\n    opt_cost, opt_fn, opt_fp = calculate_cost(y_test, opt_pred)\n    \n    print(f'--- Business Financial Impact Assessment (Based on {len(y_test)} transactions) ---')\n    print(f'No Model Cost (All default): ${base_cost:,} ({base_fn} missed frauds)')\n    print(f'Default Model Cost (0.50):   ${def_cost:,} (Savings: ${base_cost - def_cost:,})')\n    print(f'Optimized Model Cost ({opt_threshold:.2f}): ${opt_cost:,} (Savings: ${base_cost - opt_cost:,})')\n    \n    # Calculate ROI per 1 Million Transactions\n    multiplier = 1_000_000 / len(y_test)\n    savings_per_million = (base_cost - opt_cost) * multiplier\n    print(f'\\n🚀 Model saves approximately ${savings_per_million:,.0f} per 1 MILLION transactions!')")
]

# Create directories
os.makedirs('notebooks', exist_ok=True)
os.makedirs('models', exist_ok=True)
os.makedirs('data_prepared', exist_ok=True)

# Generate notebooks
create_notebook('notebooks/01_eda.ipynb', eda_cells)
create_notebook('notebooks/02_preprocessing.ipynb', prep_cells)
create_notebook('notebooks/03_modelling.ipynb', modelling_cells)
create_notebook('notebooks/04_evaluation.ipynb', evaluation_cells)

print("Notebooks re-generated successfully (code is now uncommented and executable)!")
