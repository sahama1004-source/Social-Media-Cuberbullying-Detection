import os, re, time, joblib
import numpy as np
import pandas as pd
from flask import Flask, render_template, request, send_from_directory

app = Flask(__name__)
BASE = os.path.dirname(os.path.abspath(__file__))
REPORT_DIR = os.path.join(BASE, "reports")
os.makedirs(REPORT_DIR, exist_ok=True)

# Saved leak-free pipeline: TF-IDF + scaler + SMOTE (training only) + classifier
model = joblib.load(os.path.join(BASE, "models", "logistic_regression.pkl"))
THRESHOLD = joblib.load(os.path.join(BASE, "models", "thresholds.pkl"))["Logistic Regression"]
pre = model.named_steps["pre"]
clf = model.named_steps["clf"]
FEATURE_NAMES = pre.get_feature_names_out()


def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"#\w+", "", text)
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"[^a-z\s]", "", text)
    return re.sub(r"\s+", " ", text).strip()


def build_frame(texts):
    raw = pd.Series(texts).astype(str)
    words = raw.str.split()
    df = pd.DataFrame({"clean_text": raw.apply(clean_text)})
    df["char_count"] = raw.str.len()
    df["word_count"] = words.str.len()
    df["avg_word_length"] = df["char_count"] / df["word_count"].replace(0, 1)
    df["hashtag_count"] = raw.str.count(r"#\w+")
    df["mention_count"] = raw.str.count(r"@\w+")
    df["url_count"] = raw.str.count(r"http\S+|www\S+")
    df["exclamation_count"] = raw.str.count("!")
    df["question_count"] = raw.str.count(r"\?")
    df["capital_ratio"] = raw.apply(lambda t: sum(c.isupper() for c in t) / max(len(t), 1))
    df["unique_word_ratio"] = words.apply(lambda w: len(set(w)) / max(len(w), 1))
    return df


def predict(texts):
    X = build_frame(texts)
    proba = model.predict_proba(X)[:, 1]
    labels = np.where(proba >= THRESHOLD, "Cyberbullying", "Not Cyberbullying")
    return X, proba, labels


def top_features(X_row, n=5):
    xt = pre.transform(X_row)
    xt = xt.toarray() if hasattr(xt, "toarray") else np.asarray(xt)
    contrib = xt[0] * clf.coef_[0]
    out = []
    for i in np.argsort(contrib)[::-1][:n]:
        if contrib[i] > 0:
            name = FEATURE_NAMES[i].replace("tfidf__", "word: ").replace("num__", "feature: ")
            out.append((name, round(float(contrib[i]), 3)))
    return out


@app.route("/")
def home():
    return render_template("index.html", threshold=THRESHOLD)


@app.route("/predict", methods=["POST"])
def predict_single():
    text = request.form.get("text", "").strip()
    if not text:
        return render_template("index.html", error="Please enter some text.", threshold=THRESHOLD)
    X, proba, labels = predict([text])
    result = {"label": labels[0], "prob": round(float(proba[0]) * 100, 1),
              "features": top_features(X.iloc[[0]])}
    return render_template("index.html", text=text, result=result, threshold=THRESHOLD)


@app.route("/batch", methods=["POST"])
def batch():
    f = request.files.get("file")
    if not f or not f.filename.lower().endswith(".csv"):
        return render_template("index.html", error="Please upload a .csv file.", threshold=THRESHOLD)
    try:
        data = pd.read_csv(f.stream, encoding_errors="replace")
    except Exception:
        return render_template("index.html", error="Could not read that CSV.", threshold=THRESHOLD)
    col = "tweet_text" if "tweet_text" in data.columns else data.columns[0]
    data = data.dropna(subset=[col]).head(5000)
    X, proba, labels = predict(data[col].tolist())
    out = pd.DataFrame({"text": data[col].astype(str).str[:140].values,
                        "prediction": labels,
                        "probability_%": (proba * 100).round(1)})
    n, n_bad = len(out), int((labels == "Cyberbullying").sum())
    stamp = time.strftime("%Y%m%d_%H%M%S")
    html_name, txt_name = f"report_{stamp}.html", f"report_{stamp}.txt"
    summary = (f"Cyberbullying Detection Report ({stamp})\n"
               f"Rows analysed: {n}\nFlagged as cyberbullying: {n_bad}\n"
               f"Not cyberbullying: {n - n_bad}\nDecision threshold: {THRESHOLD}\n")
    with open(os.path.join(REPORT_DIR, txt_name), "w", encoding="utf-8") as fh:
        fh.write(summary + "\n" + out.to_string(index=False))
    with open(os.path.join(REPORT_DIR, html_name), "w", encoding="utf-8") as fh:
        fh.write("<html><head><meta charset='utf-8'><title>Report</title></head><body>"
                 "<h2>Cyberbullying Detection Report</h2><pre>" + summary + "</pre>"
                 + out.to_html(index=False) + "</body></html>")
    info = {"n": n, "bad": n_bad, "good": n - n_bad, "rows": out.head(20).to_dict("records"),
            "html": html_name, "txt": txt_name}
    return render_template("index.html", batch=info, threshold=THRESHOLD)


@app.route("/reports/<path:name>")
def get_report(name):
    return send_from_directory(REPORT_DIR, name)


if __name__ == "__main__":
    app.run(debug=False)
