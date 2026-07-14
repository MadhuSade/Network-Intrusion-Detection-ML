# Network Intrusion Detection System using Machine Learning

Final project — APSCHE Short-Term Virtual Internship Program (AI/ML Track), SmartBridge.

**Author:** Madhurima Sade (23B01A4651)
**College:** Shri Vishnu Engineering College for Women (SVECW), Bhimavaram

## Overview

A Machine Learning based Network Intrusion Detection System (NIDS) that classifies network traffic as **NORMAL** or **ATTACK** using traffic-flow features (duration, protocol type, service, byte counts, error rates, etc.), inspired by the structure of the NSL-KDD benchmark dataset.

Four classifiers are trained and compared:
- Logistic Regression
- Decision Tree
- Random Forest
- Support Vector Machine (RBF kernel)

**Best result:** Decision Tree and Random Forest both exceed **99% accuracy** on the held-out test set.

## Project Structure

```
├── intrusion_detection.py                        # Full ML pipeline: data gen, preprocessing, training, evaluation, visualization
├── network_traffic_dataset.csv                   # Generated dataset (6,000 records)
├── Network_Intrusion_Detection_Report.docx        # Full project report
├── Network_Intrusion_Detection_Presentation.pptx  # Project presentation
└── README.md
```

## How to Run

```bash
pip install numpy pandas matplotlib seaborn scikit-learn
python intrusion_detection.py
```

This will:
1. Generate the traffic dataset (`network_traffic_dataset.csv`)
2. Preprocess and encode features
3. Train all 4 models and evaluate them (`model_results.csv`)
4. Save visualizations: class distribution, model comparison, confusion matrix, feature importance
5. Save a classification report (`classification_report.txt`)

## Key Results

| Model | Accuracy | Precision | Recall | F1-Score |
|---|---|---|---|---|
| Decision Tree | 99.20% | 99.49% | 99.28% | 99.38% |
| Random Forest | 99.00% | 99.38% | 99.08% | 99.23% |
| SVM | 97.00% | 96.88% | 98.56% | 97.71% |
| Logistic Regression | 90.93% | 91.66% | 94.67% | 93.14% |

## Future Scope

- Validate on real NSL-KDD / CICIDS2017 datasets
- Extend to multi-class attack-type classification (DoS, Probe, R2L, U2R)
- Deploy as a real-time packet-sniffing NIDS
- Explore LSTM Autoencoders for zero-day attack detection
