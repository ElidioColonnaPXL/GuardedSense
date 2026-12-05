"""GS-0001: SMS spam classifier (bag of words + multinomial naive Bayes).

Follows the HTB Academy "Applications of AI in InfoSec" spam lesson: NLTK clean-up (lowercase,
keep $ and !, stop words, Porter stemming), unigram + bigram counts, MultinomialNB with alpha
tuned by 5-fold grid search on F1. The difference from the lesson notebook: tuning only sees the
training split, so the test numbers below are on messages the model never saw.
"""

from __future__ import annotations

import re
from pathlib import Path

import nltk
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from guardedsense import Split, TrainResult
from guardedsense.data import require

LABELS = ["ham", "spam"]
ALPHAS = [0.01, 0.1, 0.15, 0.2, 0.25, 0.5, 0.75, 1.0]


def _nltk() -> tuple[set[str], object, object]:
    for res, path in (("stopwords", "corpora/stopwords"), ("punkt_tab", "tokenizers/punkt_tab")):
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(res, quiet=True)
    from nltk.corpus import stopwords
    from nltk.stem import PorterStemmer
    from nltk.tokenize import word_tokenize

    return set(stopwords.words("english")), PorterStemmer(), word_tokenize


def make_preprocessor():
    stop_words, stemmer, tokenize = _nltk()

    def preprocess(message: str) -> str:
        message = re.sub(r"[^a-z\s$!]", "", message.lower())
        return " ".join(stemmer.stem(w) for w in tokenize(message) if w not in stop_words)

    return preprocess


def load(data_dir: Path) -> pd.DataFrame:
    folder = require("sms-spam-collection", data_dir)
    df = pd.read_csv(folder / "SMSSpamCollection", sep="\t", header=None, names=["label", "message"], quoting=3)
    return df


def train(data_dir: Path, seed: int | None = None) -> TrainResult:
    seed = 42 if seed is None else seed
    raw = load(data_dir)
    n_raw = len(raw)
    df = raw.drop_duplicates().reset_index(drop=True)
    preprocess = make_preprocessor()
    X = df["message"].map(preprocess)
    y = (df["label"] == "spam").astype(int)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=seed, stratify=y)
    pipeline = Pipeline([
        ("vectorizer", CountVectorizer(min_df=1, max_df=0.9, ngram_range=(1, 2))),
        ("classifier", MultinomialNB()),
    ])
    grid = GridSearchCV(pipeline, {"classifier__alpha": ALPHAS}, cv=5, scoring="f1")
    grid.fit(X_train, y_train)
    model = grid.best_estimator_

    # Words and bigrams that push hardest towards spam, as "importance"
    vec, nb = model.named_steps["vectorizer"], model.named_steps["classifier"]
    log_ratio = nb.feature_log_prob_[1] - nb.feature_log_prob_[0]
    vocab = vec.get_feature_names_out()
    top = log_ratio.argsort()[::-1][:20]
    spam_terms = {f"{vocab[i]}": round(float(log_ratio[i]), 4) for i in top}

    return TrainResult(
        estimator=model,
        labels=LABELS,
        splits={"test": Split(y_test, model.predict(X_test), model.predict_proba(X_test))},
        params={
            "random_state": seed,
            "test_size": 0.2,
            "vectorizer": "CountVectorizer(min_df=1, max_df=0.9, ngram_range=(1, 2))",
            "alpha_grid": ALPHAS,
            "best_alpha": grid.best_params_["classifier__alpha"],
            "cv_f1_best": round(float(grid.best_score_), 4),
            "vocabulary_size": len(vocab),
        },
        feature_importance=spam_terms,
        data_summary={
            "messages (raw)": n_raw,
            "duplicates removed": n_raw - len(df),
            "messages used": len(df),
            "spam share": f"{y.mean():.1%}",
            "train / test": f"{len(X_train):,} / {len(X_test):,}",
        },
        notes=[
            "Feature importance here is the log-probability ratio log P(term|spam) - log P(term|ham): the 20 stemmed terms that push a message hardest towards spam.",
            "Input to the saved pipeline is preprocessed text; call make_preprocessor() from model.py on raw messages first.",
        ],
    )
