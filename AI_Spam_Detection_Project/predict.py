from pathlib import Path
import joblib

MODEL_FILE = Path("models/spam_detector.joblib")

def main():
    if not MODEL_FILE.exists():
        print("Trained model not found. First run: python train_model.py")
        return

    model = joblib.load(MODEL_FILE)
    print("AI SMS Spam Detector")
    print("Type a message and press Enter. Type 'exit' to quit.")

    while True:
        message = input("\\nEnter SMS: ").strip()
        if message.lower() == "exit":
            print("Goodbye!")
            break
        if not message:
            print("Please enter a message.")
            continue

        prediction = model.predict([message])[0]
        if prediction == "spam":
            print("Prediction: SPAM")
        else:
            print("Prediction: HAM (not spam)")

if __name__ == "__main__":
    main()
