import joblib
import pandas as pd

def predict_patient_risk(patient_data: dict, model_path: str = "artifacts/heart_disease_model.joblib") -> dict:
    pipeline = joblib.load(model_path)
    input_df = pd.DataFrame([patient_data])

    prediction = int(pipeline.predict(input_df)[0])
    probability = float(pipeline.predict_proba(input_df)[0][1])

    if probability < 0.30:
        risk_tier = "Low Risk"
    elif probability < 0.70:
        risk_tier = "Moderate Risk"
    else:
        risk_tier = "High Risk"

    return {
        "prediction": "Heart Disease Detected" if prediction == 1 else "No Heart Disease",
        "probability_percent": round(probability * 100, 2),
        "risk_tier": risk_tier
    }

if __name__ == "__main__":
    sample_patient = {
        "age": 58,
        "sex": 1,
        "cp": 3,
        "trestbps": 140,
        "chol": 245,
        "fbs": 0,
        "restecg": 1,
        "thalach": 132,
        "exang": 1,
        "oldpeak": 2.2,
        "slope": 2,
        "ca": 2,
        "thal": 3
    }

    result = predict_patient_risk(sample_patient)
    print("--- Patient Risk Assessment ---")
    for key, value in result.items():
        print(f"{key.replace('_', ' ').title()}: {value}")