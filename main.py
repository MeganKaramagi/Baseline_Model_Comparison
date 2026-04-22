from sklearn.datasets import fetch_20newsgroups
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

print("Loading 20 Newsgroups dataset...")

train = fetch_20newsgroups(
    subset="train",
    remove=("headers", "footers", "quotes"),
    shuffle=True,
    random_state=42,
)

test = fetch_20newsgroups(
    subset="test",
    remove=("headers", "footers", "quotes"),
    shuffle=True,
    random_state=42,
)

X_train = train.data
X_test = test.data
y_train = train.target
y_test = test.target

pipelines = {
    "Count + MultinomialNB": Pipeline([
        ("vec", CountVectorizer(stop_words="english", min_df=2)),
        ("clf", MultinomialNB(alpha=0.5)),
    ]),
    "Count + LogisticRegression": Pipeline([
        ("vec", CountVectorizer(stop_words="english", min_df=2, max_features=30000)),
        ("clf", LogisticRegression(max_iter=1200, C=1.0, random_state=42)),
    ]),
    "TFIDF + MultinomialNB": Pipeline([
        ("vec", TfidfVectorizer(stop_words="english", min_df=2)),
        ("clf", MultinomialNB(alpha=0.3)),
    ]),
    "TFIDF + LinearSVC": Pipeline([
        ("vec", TfidfVectorizer(stop_words="english", min_df=2, max_features=40000)),
        ("clf", LinearSVC(C=1.0, random_state=42)),
    ]),
}

print("\nBaseline Results")
print("=" * 60)

best_accuracy_model = None
best_accuracy = -1.0
best_macro_f1_model = None
best_macro_f1 = -1.0

for name, pipe in pipelines.items():
    pipe.fit(X_train, y_train)
    preds = pipe.predict(X_test)

    acc = accuracy_score(y_test, preds)
    macro_f1 = f1_score(y_test, preds, average="macro")

    print(f"{name}")
    print(f"  Accuracy  = {acc:.4f}")
    print(f"  Macro F1  = {macro_f1:.4f}\n")

    if acc > best_accuracy:
        best_accuracy = acc
        best_accuracy_model = name

    if macro_f1 > best_macro_f1:
        best_macro_f1 = macro_f1
        best_macro_f1_model = name

print("=" * 60)
print("Best by accuracy")
print(f"  {best_accuracy_model}  ->  {best_accuracy:.4f}")
print("\nBest by macro F1")
print(f"  {best_macro_f1_model}  ->  {best_macro_f1:.4f}")