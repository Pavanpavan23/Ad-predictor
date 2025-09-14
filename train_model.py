import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
import joblib

def train_model():
    df = pd.read_csv("processed_data.csv")

    X = df.drop("Clicked", axis=1)
    y = df["Clicked"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42
    )

    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)

    joblib.dump(model, "logistic_model.pkl")
    print("✅ Model trained and saved as logistic_model.pkl")

if __name__ == "__main__":
    train_model()
