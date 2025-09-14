import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, classification_report
from sklearn.model_selection import train_test_split
import joblib

def evaluate_model():
    df = pd.read_csv("processed_data.csv")

    X = df.drop("Clicked", axis=1)
    y = df["Clicked"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42
    )

    model = joblib.load("logistic_model.pkl")

    y_pred = model.predict(X_test)
    print("📊 Model Evaluation Metrics:")
    print("Accuracy:", accuracy_score(y_test, y_pred))
    print("Precision:", precision_score(y_test, y_pred))
    print("Recall:", recall_score(y_test, y_pred))
    print("\nClassification Report:\n", classification_report(y_test, y_pred))

if __name__ == "__main__":
    evaluate_model()
