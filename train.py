import os
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_20newsgroups
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline
from sklearn.metrics import (accuracy_score, f1_score,
                             classification_report, ConfusionMatrixDisplay)

CATEGORIES = ["sci.space", "rec.sport.baseball", "comp.graphics",
              "talk.politics.guns", "sci.med", "rec.autos"]

train = fetch_20newsgroups(subset="train", categories=CATEGORIES,
                           remove=("headers", "footers", "quotes"))
test = fetch_20newsgroups(subset="test", categories=CATEGORIES,
                          remove=("headers", "footers", "quotes"))

models = {
    "NaiveBayes": MultinomialNB(),
    "LogisticRegression": LogisticRegression(max_iter=1000),
    "LinearSVC": LinearSVC(),
}

best_name, best_pipe, best_f1, best_preds = None, None, 0, None
for name, clf in models.items():
    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(stop_words="english", max_df=0.7, ngram_range=(1, 2))),
        ("clf", clf),
    ])
    pipe.fit(train.data, train.target)
    preds = pipe.predict(test.data)
    acc = accuracy_score(test.target, preds)
    f1 = f1_score(test.target, preds, average="macro")
    print(f"{name:20s} accuracy={acc:.3f}  macro-F1={f1:.3f}")
    if f1 > best_f1:
        best_name, best_pipe, best_f1, best_preds = name, pipe, f1, preds

print(f"\nBest model: {best_name}")
print(classification_report(test.target, best_preds, target_names=test.target_names))

os.makedirs("models", exist_ok=True)
joblib.dump({"pipeline": best_pipe, "labels": test.target_names}, "models/model.joblib")

ConfusionMatrixDisplay.from_predictions(test.target, best_preds,
                                        display_labels=test.target_names,
                                        xticks_rotation=45)
plt.tight_layout()
plt.savefig("models/confusion_matrix.png")
print("Saved models/model.joblib and models/confusion_matrix.png")
