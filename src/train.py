import os
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

OUT = os.environ.get("VH_OUTPUTS_DIR", ".")
IN = os.environ.get("VH_INPUTS_DIR")
processed_path = os.path.join(IN, "processed-data", "processed.csv") if IN else "processed.csv"

df = pd.read_csv(processed_path)
X = df.drop("Survived", axis=1)
y = df["Survived"]

X_train, _, y_train, _ = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

model = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
model.fit(X_train, y_train)

model_path = os.path.join(OUT, "model.joblib")
joblib.dump(model, model_path)
print(f"Model trained -> {model_path}")
