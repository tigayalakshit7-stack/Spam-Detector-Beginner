import joblib

def main():
    model = joblib.load("model/spam_model.pkl")

    msg = input("Enter a message:").strip()
    pred = model.predict([msg])[0]

    print("\nPrediction:",pred.upper())

if __name__ == "__main__":
    main()
