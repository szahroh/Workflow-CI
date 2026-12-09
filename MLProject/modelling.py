import argparse
from pathlib import Path

import mlflow
import pandas as pd
from mlflow.models import infer_signature
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

parser = argparse.ArgumentParser()
parser.add_argument("--n_estimators", type=int, default=200)
parser.add_argument("--max_depth", type=int, default=10)
parser.add_argument("--min_samples_leaf", type=int, default=5)
args = parser.parse_args()

DATA = Path(__file__).resolve().parent / "telco_preprocessing"
train = pd.read_csv(DATA / "train.csv")
test = pd.read_csv(DATA / "test.csv")
X_train, y_train = train.drop(columns="Churn"), train["Churn"]
X_test, y_test = test.drop(columns="Churn"), test["Churn"]

with mlflow.start_run() as run:
    model = RandomForestClassifier(random_state=42, **vars(args))
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    mlflow.log_params(vars(args))
    mlflow.log_metrics({
        "test_accuracy": accuracy_score(y_test, pred),
        "test_f1": f1_score(y_test, pred),
        "test_roc_auc": roc_auc_score(y_test, model.predict_proba(X_test)[:, 1]),
    })
    mlflow.sklearn.log_model(
        model, "model",
        signature=infer_signature(X_train, model.predict(X_train)),
        input_example=X_train.head(5))
    Path("run_id.txt").write_text(run.info.run_id)
