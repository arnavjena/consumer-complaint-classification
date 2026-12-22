"""Small local text classifier. Only the narrative goes into the model."""

import hashlib
import re
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC

BASE = "https://huggingface.co/datasets/liri-uzh/cfpb-complaints-mini/resolve/9add3032b668ffe3bbdf546788c9c19e489d84a6/"
HASH = {
    "train": "a14a9afceb34e1098d05447a192f005658214463d4ea21d10aeaee9615c4020b",
    "test": "d1ca76d3bc9226913f912be5357f48e93f361752fd5bbda9b3916ff8d4e5b950",
}


def load(part):
    filename = f"cfpb_mini_{part}.parquet"
    path = Path("cache") / filename
    path.parent.mkdir(exist_ok=True)
    if not path.exists():
        urlretrieve(BASE + filename, path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != HASH[part]:
        raise ValueError("Unexpected archive. Check the version in data/README.md")
    return pd.read_parquet(path, columns=["text", "label"])


def clean(text):
    text = re.sub(r"\b[xX]{2,}\b|\S+@\S+|https?://\S+", " ", text)
    return " ".join(re.findall("[a-z]{2,}", text.lower()))


def splits(raw, holdout):
    test = holdout.assign(message=holdout.text.map(clean))
    d = raw.assign(message=raw.text.map(clean))
    # Keep the supplied test set intact. Exclude training copies of normalized test messages.
    d = d[(d.message != "") & ~d.message.isin(test.message)].drop_duplicates("message")
    fit, valid = train_test_split(d, test_size=0.20, stratify=d.label, random_state=17)
    return fit, valid, test


def models():
    choices = {
        "Naive Bayes": MultinomialNB(alpha=0.3),
        "Logistic regression": LogisticRegression(C=4, max_iter=500),
        "Linear SVM": LinearSVC(C=1, random_state=17),
    }
    return {
        name: make_pipeline(
            TfidfVectorizer(
                ngram_range=(1, 2), min_df=3, max_features=25000, sublinear_tf=True
            ),
            clf,
        )
        for name, clf in choices.items()
    }


def rank(model, messages):
    vectors = model[0].transform(messages)
    clf = model[-1]
    scores = (
        clf.decision_function(vectors)
        if hasattr(clf, "decision_function")
        else clf.predict_log_proba(vectors)
    )
    order = np.argsort(-scores, axis=1)
    s = np.take_along_axis(scores, order, axis=1)
    gap = s[:, 0] - s[:, 1]
    gap[vectors.getnnz(axis=1) == 0] = -1
    return clf.classes_[order[:, 0]], clf.classes_[order[:, 1]], gap


def threshold(gap, correct):
    # Try withholding 0%, 5%, ... 80%. If none meets the target, review everything.
    for cut in np.quantile(gap, np.arange(0, 0.81, 0.05)):
        use = gap >= max(0, cut)
        if use.any() and correct[use].mean() >= 0.90:
            return float(max(0, cut))
    return float("inf")
