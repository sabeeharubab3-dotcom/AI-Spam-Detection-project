from pathlib import Path
import urllib.request
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

DATA_DIR = Path("data")
OUTPUT_DIR = Path("outputs")
MODEL_DIR = Path("models")
DATA_FILE = DATA_DIR / "sms_spam.tsv"
MODEL_FILE = MODEL_DIR / "spam_detector.joblib"

# Public SMS Spam Collection mirror (tab-separated: label, message)
DATA_URL = (
    "https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/"
    "master/data/sms.tsv"
)

def download_dataset():
    DATA_DIR.mkdir(exist_ok=True)
    if DATA_FILE.exists():
        print(f"Using existing dataset: {DATA_FILE}")
        return
    print("Downloading SMS Spam dataset...")
    try:
        urllib.request.urlretrieve(DATA_URL, DATA_FILE)
        print("Dataset downloaded successfully.")
    except Exception as exc:
        raise RuntimeError(
            "Dataset download failed. Check your internet connection and run again."
        ) from exc

def main():
    print("Starting AI Spam Detection Project...")
    download_dataset()

    data = pd.read_csv(DATA_FILE, sep="\\t", header=None, names=["label", "message"])
    data = data.dropna(subset=["label", "message"])
    data["label"] = data["label"].astype(str).str.strip().str.lower()
    data["message"] = data["message"].astype(str).str.strip()
    data = data[data["label"].isin(["ham", "spam"])]
    data = data[data["message"] != ""]

    if data["label"].nunique() != 2:
        raise ValueError("Dataset must contain both 'ham' and 'spam' labels.")

    X_train, X_test, y_train, y_test = train_test_split(
        data["message"],
        data["label"],
        test_size=0.20,
        random_state=42,
        stratify=data["label"],
    )

    # TF-IDF converts message text into numerical features.
    model = Pipeline([
        ("tfidf", TfidfVectorizer(
            lowercase=True,
            stop_words="english",
            ngram_range=(1, 2),
            max_features=30000,
        )),
        ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced")),
    ])

    print("Training machine-learning model...")
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)
    report = classification_report(y_test, predictions, digits=4)
    matrix = confusion_matrix(y_test, predictions, labels=["ham", "spam"])

    MODEL_DIR.mkdir(exist_ok=True)
    OUTPUT_DIR.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_FILE)

    report_text = (
        f"AI Spam Detection - Evaluation Results\\n"
        f"Total records: {len(data)}\\n"
        f"Training records: {len(X_train)}\\n"
        f"Testing records: {len(X_test)}\\n"
        f"Accuracy: {accuracy:.4%}\\n\\n"
        f"Classification report:\\n{report}\\n"
        f"Confusion matrix (rows=true, columns=predicted; labels ham, spam):\\n"
        f"{matrix}\\n"
    )
    (OUTPUT_DIR / "results.txt").write_text(report_text, encoding="utf-8")

    print("\\nTraining completed!")
    print(f"Accuracy: {accuracy:.2%}")
    print("\\nClassification report:")
    print(report)
    print("Confusion matrix (labels: ham, spam):")
    print(matrix)
    print(f"\\nSaved model: {MODEL_FILE}")
    print(f"Saved results: {OUTPUT_DIR / 'results.txt'}")
    print("\\nNext: run  python predict.py")

if __name__ == "__main__":
    main()
