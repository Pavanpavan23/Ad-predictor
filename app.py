from flask import Flask, render_template, request
import pandas as pd
import joblib

app = Flask(__name__)

# Load the trained model
model = joblib.load("logistic_model.pkl")

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        time = float(request.form["time"])
        age = int(request.form["age"])
        income = float(request.form["income"])
        usage = float(request.form["usage"])
        male = int(request.form["male"])

        new_data = pd.DataFrame([[time, age, income, usage, male]],
                                columns=["Daily Time Spent on Site", "Age", "Area Income", "Daily Internet Usage", "Male"])

        prediction = model.predict(new_data)[0]
        result = "✅ Likely to Click" if prediction == 1 else "❌ Unlikely to Click"

    except Exception as e:
        result = f"⚠️ Error: {str(e)}"

    return render_template("index.html", result=result)

if __name__ == "__main__":
    app.run(debug=True)
