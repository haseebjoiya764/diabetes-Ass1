import os
import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score

os.makedirs("models", exist_ok=True)
os.makedirs("results", exist_ok=True)

train = pd.read_csv("data/processed/train_smote.csv")   # SMOTE wala train
test = pd.read_csv("data/processed/test_scaled.csv")    # original (SMOTE-free) test

X_train, y_train = train.drop("diabetes", axis=1), train["diabetes"]
X_test, y_test = test.drop("diabetes", axis=1), test["diabetes"]

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    "KNN": KNeighborsClassifier(n_neighbors=5),
}

rows = []
for name, model in models.items():
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    rows.append({
        "Model": name,
        "Accuracy": round(accuracy_score(y_test, pred), 4),
        "Precision": round(precision_score(y_test, pred), 4),
        "Recall": round(recall_score(y_test, pred), 4),
    })
    joblib.dump(model, f"models/{name.lower().replace(' ', '_')}.pkl")

results = pd.DataFrame(rows)
results.to_csv("results/comparison.csv", index=False)
print(results.to_markdown(index=False))
