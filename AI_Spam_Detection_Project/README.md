# AI-Based SMS Spam Detection System

## Project overview
This project uses machine learning to classify SMS text messages as:
- **spam**: unwanted or promotional messages
- **ham**: ordinary, non-spam messages

## Methodology
1. Download/load the SMS Spam dataset.
2. Clean labels and message text.
3. Split the dataset into training and testing sets.
4. Convert text into numerical features using TF-IDF.
5. Train a Logistic Regression classifier.
6. Evaluate it using accuracy, precision, recall, F1-score, and a confusion matrix.
7. Save the trained model and evaluation results.
8. Predict whether a new message is spam or ham.

## Requirements
- Python 3.9 or newer
- Internet connection for the first dataset download

## Run in VS Code (Windows PowerShell)
Open this project folder in VS Code, then run:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python train_model.py
python predict.py
```

If PowerShell blocks environment activation, you can skip activation and run:
```powershell
python -m pip install -r requirements.txt
python train_model.py
python predict.py
```

## Output files
- `data/sms_spam.tsv`: downloaded dataset
- `models/spam_detector.joblib`: trained model
- `outputs/results.txt`: evaluation results

The exact accuracy is calculated when you run the training script; it is not hard-coded.

## Report structure (for the project submission)
1. Introduction
2. Problem Statement
3. Proposed Solution
4. Background
5. Methodology
6. Dataset
7. Model Selection
8. Results
9. Conclusion

## Dataset note
The script downloads a tab-separated SMS spam dataset from a public GitHub mirror of the SMS Spam Collection. An internet connection is required for the first run. If the download source becomes unavailable, download an equivalent SMS Spam Collection TSV dataset and save it as `data/sms_spam.tsv` with two columns: label (`ham` or `spam`) and message.
