from kafka import KafkaConsumer
import json
import joblib
import pandas as pd
import shap
import numpy as np
import os
import sys

# ==========================================================
# CONNECT TO MAIN PROJECT
# ==========================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

PROJECT_DIR = os.path.abspath(
    os.path.join(BASE_DIR, "..")
)

sys.path.append(
    os.path.join(PROJECT_DIR, "financial_fraud_blockchain")
)

# ==========================================================
# IMPORT BLOCKCHAIN
# ==========================================================

from blockchain import Blockchain

# ==========================================================
# LOAD MODEL
# ==========================================================

MODEL_PATH = os.path.join(
    PROJECT_DIR,
    "financial_fraud_blockchain",
    "fraud_detection_model.pkl"
)

model = joblib.load(MODEL_PATH)

explainer = shap.TreeExplainer(model)

blockchain = Blockchain()

# ==========================================================
# KAFKA CONSUMER
# ==========================================================

consumer = KafkaConsumer(
    "transactions",
    bootstrap_servers="localhost:9092",
    auto_offset_reset="latest",
    value_deserializer=lambda x: json.loads(x.decode("utf-8"))
)

print("=" * 60)
print(" Real-Time Fraud Consumer Started ")
print("=" * 60)

# ==========================================================
# START LISTENING
# ==========================================================

for message in consumer:

    try:

        transaction = message.value

        print("\nTransaction Received")

        # ----------------------------------------
        # Convert to DataFrame
        # ----------------------------------------

        df = pd.DataFrame([transaction])

        # ----------------------------------------
        # Prediction
        # ----------------------------------------

        prediction = model.predict(df)[0]

        probability = model.predict_proba(df)[0][1]

        # ----------------------------------------
        # SHAP
        # ----------------------------------------

        shap_values = explainer.shap_values(df)

        shap_result = {}

        for feature, value in zip(df.columns, shap_values[0]):
            shap_result[feature] = float(value)

        # ----------------------------------------
        # Blockchain
        # ----------------------------------------

        block = {

            "transaction": transaction,

            "prediction": int(prediction),

            "risk_score": float(probability),

            "shap": shap_result

        }

        blockchain.add_block(block)

        # ----------------------------------------
        # Output
        # ----------------------------------------

        print("---------------------------------------")

        if prediction == 1:

            print(" FRAUD DETECTED ")

        else:

            print(" LEGITIMATE TRANSACTION ")

        print(f"Risk Score : {probability:.4f}")

        print("Saved to Blockchain")

        print("---------------------------------------")

    except Exception as e:

        print("Error :", e)