import os
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from imblearn.over_sampling import SMOTE

os.makedirs("data/processed", exist_ok=True)

df = pd.read_csv("data/raw/diabetes.csv")
X = df.drop("diabetes", axis=1)
y = df["diabetes"]

# 1) 80/20 stratified split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# 2) Min-Max scaling (scaler sirf train par fit hota hai)
scaler = MinMaxScaler()
X_train_s = pd.DataFrame(scaler.fit_transform(X_train), columns=X.columns, index=X_train.index)
X_test_s = pd.DataFrame(scaler.transform(X_test), columns=X.columns, index=X_test.index)

# 3) SMOTE sirf training data par
smote = SMOTE(random_state=42)
X_train_sm, y_train_sm = smote.fit_resample(X_train_s, y_train)
X_train_sm = pd.DataFrame(X_train_sm, columns=X.columns)

print("Train class counts BEFORE SMOTE:\n", y_train.value_counts())
print("Train class counts AFTER SMOTE:\n", y_train_sm.value_counts())
print("Test class counts:\n", y_test.value_counts())

# 4) Har version save karo
def save(X_, y_, name):
    out = X_.copy()
    out["diabetes"] = pd.Series(y_).values
    out.to_csv(f"data/processed/{name}.csv", index=False)

save(X_train, y_train, "train_split")        # split, unscaled
save(X_test, y_test, "test_split")           # original untouched test
save(X_train_s, y_train, "train_scaled")     # scaled
save(X_test_s, y_test, "test_scaled")        # scaled test
save(X_train_sm, y_train_sm, "train_smote")  # scaled + SMOTE
joblib.dump(scaler, "data/processed/minmax_scaler.pkl")
print("Done!")
