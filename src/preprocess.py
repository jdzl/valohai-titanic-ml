import os
import pandas as pd
from sklearn.preprocessing import LabelEncoder

OUT = os.environ.get("VH_OUTPUTS_DIR", ".")

df = pd.read_csv("data/train.csv")
df = df[["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked", "Survived"]].copy()

df["Age"] = df["Age"].fillna(df["Age"].median())
df["Fare"] = df["Fare"].fillna(df["Fare"].median())
df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])

for col in ["Sex", "Embarked"]:
    df[col] = LabelEncoder().fit_transform(df[col].astype(str))

out_path = os.path.join(OUT, "processed.csv")
df.to_csv(out_path, index=False)
print(f"Dataset processed -> {out_path} ({len(df)} rows)")
