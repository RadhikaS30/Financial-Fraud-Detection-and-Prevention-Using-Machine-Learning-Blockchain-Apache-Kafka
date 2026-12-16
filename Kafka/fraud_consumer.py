from kafka import KafkaConsumer
import json
import pandas as pd
import joblib

# Load trained fraud model
model = joblib.load(
    r"D:\Fraud_Detection_Project\financial_fraud_blockchain\fraud_detection_model.pkl"
)

consumer = KafkaConsumer(
    "transactions",
    bootstrap_servers="localhost:9092",
    auto_offset_reset="latest"
)

print("Fraud Consumer Started...")
for message in consumer:

    transaction = json.loads(
        message.value.decode("utf-8")
    )

    print("Transaction Received:", transaction)

    df = pd.DataFrame([transaction])

    prediction = model.predict(df)[0]

    probability = model.predict_proba(df)[0][1]

    print(
        f"Prediction: {prediction} | "
        f"Risk Score: {probability:.4f}"
    )
    

    if probability > 0.80:
        print("🚨 HIGH RISK FRAUD ALERT 🚨")
    elif prediction == 1:
        print("⚠️ FRAUD DETECTED")
    else:
        print("✅ LEGIT TRANSACTION")

    print("-" * 50)