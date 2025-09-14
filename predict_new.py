import pandas as pd
import joblib

def predict_new(data_dict):
    # Load model
    model = joblib.load("logistic_model.pkl")

    new_data = pd.DataFrame([data_dict])

    prediction = model.predict(new_data)[0]
    print("Prediction:", "✅ Likely to Click" if prediction == 1 else "❌ Unlikely to Click")

if __name__ == "__main__":
    new_user = {
        "Daily Time Spent on Site": 68.95,
        "Age": 35,
        "Area Income": 61833.90,
        "Daily Internet Usage": 256.09,
        "Male": 0
    }
    predict_new(new_user)
