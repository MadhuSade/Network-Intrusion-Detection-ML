"""
Network Intrusion Detection System using Machine Learning
Author: Madhurima Sade (23B01A4651)
SmartBridge APSCHE AI/ML Virtual Internship - Final Project
-------------------------------------------------------------
This project builds a Machine Learning based Network Intrusion
Detection System (NIDS) that classifies network traffic as
NORMAL or ATTACK (intrusion) based on traffic features.

Since public intrusion datasets (like NSL-KDD) are large, this
script generates a realistic synthetic dataset that mimics the
structure of NSL-KDD (duration, protocol type, service, byte
counts, error rates, etc.) so the pipeline runs end-to-end
without external downloads, and follows the exact same ML
workflow you'd use on the real dataset.
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                              f1_score, confusion_matrix, classification_report)

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

# ---------------------------------------------------------------
# 1. DATA GENERATION (simulating NSL-KDD style network traffic)
# ---------------------------------------------------------------
def generate_dataset(n_samples=6000):
    protocols = ['tcp', 'udp', 'icmp']
    services = ['http', 'ftp', 'smtp', 'dns', 'ssh', 'private']
    flags = ['SF', 'S0', 'REJ', 'RSTR']

    data = {
        'duration': np.random.exponential(scale=50, size=n_samples).round(2),
        'protocol_type': np.random.choice(protocols, n_samples, p=[0.7, 0.2, 0.1]),
        'service': np.random.choice(services, n_samples),
        'flag': np.random.choice(flags, n_samples),
        'src_bytes': np.random.exponential(scale=500, size=n_samples).round(0),
        'dst_bytes': np.random.exponential(scale=300, size=n_samples).round(0),
        'wrong_fragment': np.random.poisson(0.1, n_samples),
        'urgent': np.random.poisson(0.02, n_samples),
        'count': np.random.poisson(10, n_samples),
        'srv_count': np.random.poisson(8, n_samples),
        'serror_rate': np.random.beta(0.5, 5, n_samples).round(3),
        'rerror_rate': np.random.beta(0.5, 5, n_samples).round(3),
        'same_srv_rate': np.random.beta(5, 2, n_samples).round(3),
        'diff_srv_rate': np.random.beta(2, 5, n_samples).round(3),
    }
    df = pd.DataFrame(data)

    # Label logic: higher error rates / wrong fragments / urgent flags
    # / high counts push traffic towards being an "attack"
    attack_score = (
        df['serror_rate'] * 3 +
        df['rerror_rate'] * 2 +
        df['wrong_fragment'] * 1.5 +
        df['urgent'] * 2 +
        (df['count'] > 20).astype(int) * 1.5 +
        (df['diff_srv_rate'] > 0.5).astype(int)
    )
    threshold = attack_score.quantile(0.65)
    df['label'] = np.where(attack_score > threshold, 'attack', 'normal')

    return df


# ---------------------------------------------------------------
# 2. PREPROCESSING
# ---------------------------------------------------------------
def preprocess(df):
    df = df.copy()
    label_encoders = {}
    for col in ['protocol_type', 'service', 'flag']:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])
        label_encoders[col] = le

    target_le = LabelEncoder()
    df['label_enc'] = target_le.fit_transform(df['label'])  # normal=0/1, attack=other

    X = df.drop(columns=['label', 'label_enc'])
    y = df['label_enc']

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    return X_scaled, y, X.columns.tolist(), target_le


# ---------------------------------------------------------------
# 3. TRAIN & EVALUATE MULTIPLE MODELS
# ---------------------------------------------------------------
def train_and_evaluate(X, y):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=RANDOM_STATE, stratify=y
    )

    models = {
        'Logistic Regression': LogisticRegression(max_iter=1000),
        'Decision Tree': DecisionTreeClassifier(random_state=RANDOM_STATE),
        'Random Forest': RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE),
        'SVM': SVC(kernel='rbf', probability=True, random_state=RANDOM_STATE),
    }

    results = []
    fitted_models = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred)
        rec = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)

        results.append({
            'Model': name, 'Accuracy': acc, 'Precision': prec,
            'Recall': rec, 'F1-Score': f1
        })
        fitted_models[name] = (model, y_pred)

    results_df = pd.DataFrame(results).sort_values(by='Accuracy', ascending=False)
    return results_df, fitted_models, X_test, y_test


# ---------------------------------------------------------------
# 4. VISUALIZATIONS
# ---------------------------------------------------------------
def make_visuals(df, results_df, fitted_models, y_test, out_dir='.'):
    sns.set_style("whitegrid")

    # Class distribution
    plt.figure(figsize=(5, 4))
    sns.countplot(x='label', data=df, palette=['#2e7d32', '#c62828'])
    plt.title('Traffic Class Distribution')
    plt.tight_layout()
    plt.savefig(f'{out_dir}/class_distribution.png', dpi=150)
    plt.close()

    # Model comparison bar chart
    plt.figure(figsize=(7, 4.5))
    results_melted = results_df.melt(id_vars='Model', var_name='Metric', value_name='Score')
    sns.barplot(data=results_melted, x='Model', y='Score', hue='Metric')
    plt.title('Model Performance Comparison')
    plt.ylim(0, 1.05)
    plt.xticks(rotation=15)
    plt.tight_layout()
    plt.savefig(f'{out_dir}/model_comparison.png', dpi=150)
    plt.close()

    # Confusion matrix for best model
    best_model_name = results_df.iloc[0]['Model']
    _, y_pred_best = fitted_models[best_model_name]
    cm = confusion_matrix(y_test, y_pred_best)
    plt.figure(figsize=(4.5, 4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Attack', 'Normal'], yticklabels=['Attack', 'Normal'])
    plt.title(f'Confusion Matrix - {best_model_name}')
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.tight_layout()
    plt.savefig(f'{out_dir}/confusion_matrix.png', dpi=150)
    plt.close()

    # Feature importance (Random Forest)
    if 'Random Forest' in fitted_models:
        rf_model, _ = fitted_models['Random Forest']
        importances = pd.Series(rf_model.feature_importances_, index=feature_names)
        importances = importances.sort_values(ascending=False)
        plt.figure(figsize=(7, 4.5))
        sns.barplot(x=importances.values, y=importances.index, color='#1565c0')
        plt.title('Feature Importance (Random Forest)')
        plt.tight_layout()
        plt.savefig(f'{out_dir}/feature_importance.png', dpi=150)
        plt.close()

    return best_model_name


if __name__ == '__main__':
    print("Generating dataset...")
    df = generate_dataset()
    df.to_csv('network_traffic_dataset.csv', index=False)
    print(f"Dataset shape: {df.shape}")
    print(df['label'].value_counts())

    print("\nPreprocessing...")
    X, y, feature_names, target_le = preprocess(df)

    print("\nTraining models...")
    results_df, fitted_models, X_test, y_test = train_and_evaluate(X, y)
    print("\nModel Results:\n", results_df.to_string(index=False))

    print("\nGenerating visualizations...")
    best_model = make_visuals(df, results_df, fitted_models, y_test)
    print(f"\nBest performing model: {best_model}")

    results_df.to_csv('model_results.csv', index=False)

    best_estimator, best_preds = fitted_models[best_model]
    report = classification_report(y_test, best_preds, target_names=['Attack', 'Normal'])
    with open('classification_report.txt', 'w') as f:
        f.write(f"Best Model: {best_model}\n\n")
        f.write(report)
    print("\nDone. All outputs saved.")
