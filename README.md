# Social Media Cyberbullying Detection

A Python machine-learning project that classifies social-media text as **Cyberbullying** or **Not Cyberbullying**. It includes a model-training/analysis script, a Flask web application for single-post and CSV batch predictions, saved model files, and generated evaluation charts.

## Project structure

```text
cyberbullying-detection/
├── app.py
├── cyberbullying_project.py
├── requirements.txt
├── sample_batch.csv
├── models/
│   ├── logistic_regression.pkl
│   ├── random_forest.pkl
│   └── thresholds.pkl
├── templates/
│   └── index.html
├── charts/
│   └── ... evaluation charts ...
└── reports/                 # generated when the app runs; not committed
```

## Features

- Text preprocessing: lowercasing and removal of URLs, hashtags, mentions, and non-letter characters.
- TF-IDF word and bigram features combined with 10 text-metadata features.
- Random Forest and Logistic Regression model evaluation.
- SMOTE applied within the training pipeline.
- Evaluation using accuracy, precision, recall, F1-score, ROC-AUC, stratified cross-validation, ROC curves, and confusion matrices.
- Flask interface for single-post prediction and CSV batch analysis.
- Batch reports generated in HTML and TXT formats.

## Run the web application

Python 3.10 or 3.11 is recommended. Create and activate a virtual environment, then install dependencies:

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# macOS/Linux
source .venv/bin/activate

pip install -r requirements.txt
python app.py
```

Open the local address printed by Flask (normally `http://127.0.0.1:5000`). Enter one post to classify it, or upload a CSV file. The batch endpoint accepts a `tweet_text` column or uses the first column, and processes up to 5,000 rows.

## Re-run model training / analysis

`cyberbullying_project.py` is the analysis and training script originally exported from Google Colab. It expects a dataset named `cyberbullying_tweets.csv` in the working directory. **That dataset is not included in this repository**; obtain it from a source you are permitted to use before running the script. The script also contains Google Colab-specific download code near the end, so those download cells are intended for Colab rather than a normal local Python environment.

The saved `.pkl` files allow the Flask app to run without retraining. Only load pickle/joblib model files from sources you trust.

## Important note

This is an automated text-classification aid, not a definitive determination of harassment or intent. Review flagged content in context and do not use the model as the sole basis for moderation decisions.
