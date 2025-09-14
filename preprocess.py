import pandas as pd

def load_and_preprocess(filepath):
    df = pd.read_csv(filepath)

    print("Original Data:")
    print(df.head())

    # Drop unused columns
    df = df.drop(["Ad Topic Line", "City", "Country", "Timestamp"], axis=1)

    # Rename target column
    df = df.rename(columns={"Clicked on Ad": "Clicked"})

    print("\nMissing values per column:")
    print(df.isnull().sum())

    df.to_csv("processed_data.csv", index=False)
    print("\n✅ Processed data saved as processed_data.csv")

    return df

if __name__ == "__main__":
    filepath = "advertising.csv"
    load_and_preprocess(filepath)
