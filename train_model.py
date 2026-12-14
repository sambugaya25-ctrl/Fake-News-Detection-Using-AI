
import pandas as pd
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report

print("Loading datasets...")

fake = pd.read_csv("data/Fake.csv")
real = pd.read_csv("data/True.csv")

fake["label"] = 0
real["label"] = 1

data = pd.concat([fake, real], ignore_index=True)

data["text"] = (
    data["title"].fillna("") + " " +
    data["text"].fillna("")
)

data = data[["text", "label"]].drop_duplicates()
data = data[data["text"].str.strip() != ""]

X = data["text"]
y = data["label"]

print("Preparing training and testing data...")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model = Pipeline([
    ("tfidf", TfidfVectorizer(
        stop_words="english",
        max_features=50000
    )),
    ("classifier", LogisticRegression(max_iter=1000))
])

print("Training model...")

model.fit(X_train, y_train)

predictions = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, predictions))
print(classification_report(
    y_test, predictions,
    target_names=["Fake", "Real"]
))

os.makedirs("model", exist_ok=True)

joblib.dump(model, "model/fake_news_model.pkl")

print("Model saved successfully!")
