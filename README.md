# valohai-titanic-ml

Reproducible ML pipeline for the Titanic survival prediction problem, packaged with Docker and orchestrated as a Valohai pipeline.

## Pipeline

Three sequential steps defined in `valohai.yaml`:

1. **preprocess** — loads `data/train.csv`, imputes missing values, encodes categorical features, writes `processed.csv`.
2. **train** — trains a `RandomForestClassifier` on the preprocessed data, writes `model.joblib`.
3. **evaluate** — loads the trained model and reports accuracy and classification metrics on the held-out test split.

## Project structure

```
.
├── Dockerfile
├── valohai.yaml
├── requirements.txt
├── data/
│   └── train.csv
└── src/
    ├── preprocess.py
    ├── train.py
    └── evaluate.py
```

## Run locally with Docker

```bash
docker build -t titanic-ml .
docker run --rm titanic-ml
```

## Run locally without Docker

```bash
pip install -r requirements.txt
python src/preprocess.py
python src/train.py
python src/evaluate.py
```

## Run on Valohai

1. Connect this repository under **Settings → Repository**.
2. Go to **Pipelines → Create Pipeline**, choose `training-pipeline`, and run.
