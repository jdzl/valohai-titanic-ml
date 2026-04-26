import os
import pandas as pd
import joblib
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split

IN = os.environ.get("VH_INPUTS_DIR")
processed_path = os.path.join(IN, "processed-data", "processed.csv") if IN else "processed.csv"
model_path = os.path.join(IN, "trained-model", "model.joblib") if IN else "model.joblib"

df = pd.read_csv(processed_path)
X = df.drop("Survived", axis=1)
y = df["Survived"]

# Same split as train.py to evaluate on the held-out test set
_, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

model = joblib.load(model_path)
pred = model.predict(X_test)

print(f"accuracy: {accuracy_score(y_test, pred):.4f}")
print(classification_report(y_test, pred))
