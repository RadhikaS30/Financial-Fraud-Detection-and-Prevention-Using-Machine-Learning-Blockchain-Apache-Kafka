# Financial Fraud Detection and Prevention Using Machine Learning, Blockchain & Apache Kafka

<p align="center">
  <strong>An Intelligent, Explainable and Secure Financial Fraud Detection System</strong>
</p>

## Overview

Financial fraud is a major challenge in digital payment systems and banking transactions. This project focuses on developing an intelligent fraud detection and prevention framework using Machine Learning, Deep Learning, Blockchain technology, and Apache Kafka.

The system explores multiple predictive models to identify fraudulent financial transactions while incorporating explainable AI techniques for model interpretation, blockchain-based transaction integrity verification, and real-time transaction stream processing.

Developed as part of an AI/ML research internship at **National Institute of Technology (NIT), Tiruchirappalli**.

## Objectives

- Develop intelligent models to identify fraudulent financial transactions.
- Evaluate and compare multiple Machine Learning and Deep Learning approaches.
- Handle highly imbalanced financial transaction datasets.
- Improve model interpretability using Explainable AI.
- Explore blockchain-based transaction integrity verification.
- Implement real-time transaction stream processing using Apache Kafka.

## Key Features

- **Fraud Detection:** Machine Learning and Deep Learning approaches for identifying suspicious transactions.
- **Multiple Model Evaluation:** Comparison of different classification algorithms.
- **Data Preprocessing:** Data cleaning, feature engineering, and transformation.
- **Class Imbalance Handling:** SMOTE-based oversampling techniques.
- **Hyperparameter Optimization:** Model tuning using Optuna.
- **Explainable AI:** SHAP-based feature importance and prediction interpretation.
- **Blockchain Integration:** SHA-256 hashing for transaction integrity verification.
- **Real-Time Processing:** Apache Kafka-based transaction streaming exploration.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Machine Learning | Scikit-learn, XGBoost |
| Deep Learning | TensorFlow, Keras |
| Algorithms | Random Forest, LightGBM, CatBoost, Logistic Regression |
| Data Processing | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn |
| Explainable AI | SHAP |
| Optimization | Optuna |
| Imbalanced Learning | SMOTE |
| Blockchain | SHA-256 |
| Stream Processing | Apache Kafka |

## Machine Learning Models

The project explores and evaluates multiple algorithms, including:

1. XGBoost
2. Random Forest
3. LightGBM
4. CatBoost
5. Logistic Regression
6. Deep Learning models

XGBoost was selected as the final model based on the evaluation conducted during the project.

## Datasets

The project works with multiple financial fraud detection datasets:

- Credit Card Fraud Detection Dataset
- PaySim Dataset
- BankSim Dataset
- Elliptic Dataset
- PS_20174392719 Dataset

These datasets provide transaction-related information for training and evaluating fraud detection approaches.

## System Architecture

The proposed framework consists of the following major components:

1. **Data Collection:** Collect financial transaction datasets.
2. **Data Preprocessing:** Clean data, engineer features, and handle missing values.
3. **Model Training:** Train multiple ML and DL models.
4. **Model Evaluation:** Compare performance using appropriate classification metrics.
5. **Explainability:** Interpret model predictions using SHAP.
6. **Blockchain Verification:** Generate SHA-256 hashes to support transaction integrity verification.
7. **Real-Time Processing:** Explore Kafka-based transaction streaming.

## Evaluation Metrics

The models are evaluated using:

- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix
- ROC-AUC Score

For imbalanced fraud detection datasets, particular attention is given to precision, recall, F1-score, and ROC-AUC rather than accuracy alone.

## Project Structure

```text
Financial-Fraud-Detection-Blockchain/
│
├── datasets/
│
├── notebooks/
│
├── models/
│
├── src/
│   ├── preprocessing/
│   ├── training/
│   ├── evaluation/
│   ├── blockchain/
│   └── kafka/
│
├── results/
│
├── visualizations/
│
├── requirements.txt
│
├── README.md
│
└── LICENSE
```

*Note: Update this structure to match the actual files and folders in your repository.*

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/RadhikaS30/Financial-Fraud-Detection-Blockchain.git
```

### 2. Navigate to the Project

```bash
cd Financial-Fraud-Detection-Blockchain
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

### 4. Activate the Environment

Windows:

```bash
venv\Scripts\activate
```

Linux / macOS:

```bash
source venv/bin/activate
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the Project

Run the relevant training or evaluation notebook/script provided in the repository.

## Research and Learning Outcomes

Through this project, I gained practical experience in:

- Financial fraud detection using Machine Learning.
- Working with large-scale and imbalanced datasets.
- Model development, evaluation, and optimization.
- Explainable AI and model interpretability.
- Blockchain-based data integrity concepts.
- Real-time data processing with Apache Kafka.
- Integrating multiple technologies into an AI-driven framework.

## Internship Information

**Organization:** National Institute of Technology (NIT), Tiruchirappalli

**Domain:** Artificial Intelligence and Machine Learning

**Project Title:** Financial Fraud Detection and Prevention Using Blockchain and Apache Kafka

## Author

**Radhika S**

- GitHub: https://github.com/RadhikaS30
- LinkedIn: https://www.linkedin.com/in/radhikashankar205/

## Future Enhancements

- Develop a complete real-time fraud detection pipeline.
- Integrate a live transaction monitoring dashboard.
- Improve fraud detection using advanced ensemble and deep learning models.
- Expand blockchain verification capabilities.
- Deploy the framework as a scalable cloud-based application.

## Acknowledgements

I would like to express my gratitude to the mentors and faculty associated with the internship at **National Institute of Technology, Tiruchirappalli**, for their guidance and support throughout this project.

---

**If you find this project interesting, consider giving the repository a star!**
