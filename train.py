import os 
import pandas as pd 
import joblib

from sklearn.model_selection import train_test_split 
from sklearn.pipeline import Pipeline 
from sklearn.feature_extraction.text import TfidfVectorizer 
from sklearn.naive_bayes import MultinomialNB 
from sklearn.metrics import accuracy_score, classification_report

def main():
    os.makedirs("model", exist_ok=True)

    df = pd.read_csv("sample_data.csv")
    X = df["text"].astype(str)
    y = df["label"].astype(str)

    X_train, X_test, y_train, y_test = train_test_split(
        X,y,test_size=0.25, random_state=42, stratify=y
        )

    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer()),
        ("clf",MultinomialNB())
        ])

    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    print("Accuracy:", round(acc,4))
    print("\nClassification Report:\n", classification_report(y_test,y_pred))

    joblib.dump(pipeline, "model/spam_model.pkl")
    print("\n Saved model: model/spam_model.pkl")


if __name__ == "__main__": 
    main()
