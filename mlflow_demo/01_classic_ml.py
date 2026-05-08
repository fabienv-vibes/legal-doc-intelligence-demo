# Databricks notebook source
# MAGIC %md
# MAGIC # MLflow Demo · Part 1 — Classic ML on the legal corpus
# MAGIC
# MAGIC **Audience:** ML / MLOps engineers, data scientists, ML platform leads.
# MAGIC
# MAGIC **What this shows:**
# MAGIC 1. `mlflow.sklearn.autolog()` — zero-glue experiment tracking
# MAGIC 2. **Unity Catalog Model Registry** — versioned models, lineage from feature table → model → endpoint
# MAGIC 3. **Aliases** (`@champion`, `@challenger`) — first-class promotion semantics, no stage-name strings
# MAGIC 4. **Scale-to-zero serverless model serving** — one API call, costs nothing when idle
# MAGIC
# MAGIC **Task:** classify CUAD legal contracts into one of 20 `doc_class` labels using only metadata features (parties count, governing law, year, term length, clause flags). No text content — keeps the demo fast and the feature engineering legible.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Setup

# COMMAND ----------

# MAGIC %pip install -q --upgrade "mlflow[databricks]>=3.1.0" scikit-learn>=1.4 pandas>=2.0
# MAGIC %restart_python

# COMMAND ----------

import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient

CATALOG = "legal_demo"
SCHEMA = "legal_doc_search"
GOLD_TABLE = f"{CATALOG}.{SCHEMA}.gold_documents_searchable"
MODEL_NAME = f"{CATALOG}.{SCHEMA}.doc_class_classifier"
EXPERIMENT = "/Users/<your-email>/legal_doc_search_mlflow_demo"  # path under your workspace user folder

mlflow.set_registry_uri("databricks-uc")
mlflow.set_experiment(EXPERIMENT)
mlflow.sklearn.autolog(log_models=False, log_input_examples=True, silent=True)

print(f"Tracking URI:  {mlflow.get_tracking_uri()}")
print(f"Registry URI:  {mlflow.get_registry_uri()}")
print(f"Experiment:    {EXPERIMENT}")
print(f"UC Model:      {MODEL_NAME}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Load the gold table
# MAGIC
# MAGIC `gold_documents_searchable` is the materialized view from the SDP pipeline (`02_pipeline.py`). 510 rows, 20 doc classes, 58 unclassified rows that we drop for training.

# COMMAND ----------

import pandas as pd

pdf = (
    spark.table(GOLD_TABLE)
    .select(
        "doc_id",
        "doc_class",
        "parties",
        "governing_law",
        "effective_date",
        "term_length_months",
        "has_indemnification",
        "has_termination_for_cause",
        "has_change_of_control",
        "file_size_bytes",
        "title",
    )
    .toPandas()
)

print(f"Total rows: {len(pdf)}")
print(f"Rows with doc_class: {pdf['doc_class'].notna().sum()}")
print(f"Class distribution:")
print(pdf["doc_class"].value_counts())

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Feature engineering
# MAGIC
# MAGIC Avoid leakage: `category_from_filename` is the upstream source for `doc_class` so we deliberately exclude it. We use:
# MAGIC - `parties_count` — count of named parties (proxy for deal complexity)
# MAGIC - `governing_law_top` — top-15 jurisdictions, everything else → `Other`
# MAGIC - `effective_year` — year of effective date (-1 if missing)
# MAGIC - `term_length_months` — kept as numeric (-1 if missing)
# MAGIC - 3 clause flags (boolean)
# MAGIC - `log_file_size`, `title_word_count` — weak text-shape signals

# COMMAND ----------

import numpy as np

def engineer(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out = out[out["doc_class"].notna()].reset_index(drop=True)

    out["parties_count"] = out["parties"].apply(lambda x: len(x) if x is not None else 0)
    out["effective_year"] = pd.to_datetime(out["effective_date"], errors="coerce").dt.year.fillna(-1).astype(int)
    out["term_length_months"] = out["term_length_months"].fillna(-1).astype(int)
    out["log_file_size"] = np.log1p(out["file_size_bytes"].astype(float))
    out["title_word_count"] = out["title"].fillna("").str.split().apply(len)

    top_law = out["governing_law"].value_counts().nlargest(15).index.tolist()
    out["governing_law_top"] = out["governing_law"].where(out["governing_law"].isin(top_law), "Other").fillna("Unknown")

    feat_cols = [
        "parties_count", "governing_law_top", "effective_year",
        "term_length_months", "has_indemnification",
        "has_termination_for_cause", "has_change_of_control",
        "log_file_size", "title_word_count",
    ]
    return out[feat_cols + ["doc_class"]]

feats = engineer(pdf)
print(f"Training rows: {len(feats)}")
feats.head()

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Train + log two model variants
# MAGIC
# MAGIC **Watch the experiment UI as runs land** — `mlflow.sklearn.autolog()` captures params, metrics, and the `estimator.html` representation automatically. The `with mlflow.start_run()` block scopes one run per model.

# COMMAND ----------

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from mlflow.models.signature import infer_signature

X = feats.drop(columns=["doc_class"])
y = feats["doc_class"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

categorical = ["governing_law_top"]
numeric = [c for c in X.columns if c not in categorical]
preprocess = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(with_mean=False), numeric),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
    ]
)

eval_data = X_test.copy()
eval_data["label"] = y_test.values
signature = infer_signature(X_train, y_train)


def train_and_eval(name: str, estimator) -> str:
    with mlflow.start_run(run_name=name) as run:
        pipe = Pipeline([("preprocess", preprocess), ("clf", estimator)])
        pipe.fit(X_train, y_train)

        mlflow.sklearn.log_model(
            sk_model=pipe,
            name="model",
            signature=signature,
            input_example=X_train.head(3),
        )

        result = mlflow.evaluate(
            model=f"runs:/{run.info.run_id}/model",
            data=eval_data,
            targets="label",
            model_type="classifier",
            evaluators="default",
        )
        print(f"{name} metrics:")
        for k, v in sorted(result.metrics.items()):
            print(f"  {k}: {v}")
        return run.info.run_id


lr_run_id = train_and_eval(
    "logistic_regression",
    LogisticRegression(max_iter=2000, class_weight="balanced"),
)
rf_run_id = train_and_eval(
    "random_forest",
    RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=42, n_jobs=-1),
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Register both runs to Unity Catalog
# MAGIC
# MAGIC `mlflow.register_model(...)` with a UC three-part name. **Click into the model in the UC explorer** to show: model card, versions list, and the Lineage tab linking the model back to the gold table.

# COMMAND ----------

lr_version = mlflow.register_model(model_uri=f"runs:/{lr_run_id}/model", name=MODEL_NAME)
rf_version = mlflow.register_model(model_uri=f"runs:/{rf_run_id}/model", name=MODEL_NAME)
print(f"Logistic Regression -> v{lr_version.version}")
print(f"Random Forest       -> v{rf_version.version}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6. Promote with aliases — `@champion` / `@challenger`
# MAGIC
# MAGIC No stage-name strings. The serving endpoint binds to `@champion` so promoting a new version is a one-line metadata flip. **This is the mechanism Azure ML Studio doesn't ship.**

# COMMAND ----------

client = MlflowClient()


def get_run_metric(run_id: str, metric: str) -> float:
    return client.get_run(run_id).data.metrics.get(metric, float("-inf"))

lr_f1 = get_run_metric(lr_run_id, "f1_score")
rf_f1 = get_run_metric(rf_run_id, "f1_score")
print(f"LR weighted F1: {lr_f1:.3f}    RF weighted F1: {rf_f1:.3f}")

if rf_f1 >= lr_f1:
    champion_v, challenger_v = rf_version.version, lr_version.version
else:
    champion_v, challenger_v = lr_version.version, rf_version.version

client.set_registered_model_alias(name=MODEL_NAME, alias="champion", version=champion_v)
client.set_registered_model_alias(name=MODEL_NAME, alias="challenger", version=challenger_v)
print(f"@champion  -> v{champion_v}")
print(f"@challenger -> v{challenger_v}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 7. Smoke-test the champion (in-process)
# MAGIC
# MAGIC Load by alias and predict on a held-out row. We deploy this same alias to a serving endpoint in the next cell.

# COMMAND ----------

champion_model = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}@champion")
print("Sample prediction (held-out row):")
print(f"  Input: {X_test.iloc[0].to_dict()}")
print(f"  True:  {y_test.iloc[0]}")
print(f"  Pred:  {champion_model.predict(X_test.head(1))[0]}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 8. Next: deploy `@champion` to a serving endpoint
# MAGIC
# MAGIC Skip to the **demo dialog** — we'll create the endpoint with the ai-dev-kit `manage_serving_endpoint` MCP tool from the chat (one tool call, no UI clicking) and then query it from this notebook.
# MAGIC
# MAGIC Endpoint name: `legal-doc-class-classifier`
# MAGIC Workload: CPU, scale-to-zero enabled, 1 small unit.
# MAGIC Bound to model: `models:/{MODEL_NAME}@champion`

# COMMAND ----------

# Once the endpoint is created, query it:
import os
import requests
import json

ENDPOINT_NAME = "legal-doc-class-classifier"
# Set this to your workspace URL (e.g. https://my-workspace.cloud.databricks.com)
WORKSPACE_HOST = os.environ.get("DATABRICKS_HOST", "https://<your-workspace>.cloud.databricks.com")

# In a notebook, dbutils gives us a workspace token automatically.
token = dbutils.notebook.entry_point.getDbutils().notebook().getContext().apiToken().get()

payload = {
    "dataframe_records": X_test.head(2).to_dict(orient="records")
}

resp = requests.post(
    f"{WORKSPACE_HOST}/serving-endpoints/{ENDPOINT_NAME}/invocations",
    headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
    data=json.dumps(payload),
    timeout=60,
)
print(f"Status: {resp.status_code}")
print(f"Response: {resp.json()}")
print(f"True labels: {y_test.head(2).tolist()}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## What we showed
# MAGIC
# MAGIC | Capability | Where it landed |
# MAGIC | --- | --- |
# MAGIC | Auto experiment tracking | `mlflow.sklearn.autolog()` — zero glue code |
# MAGIC | Multi-run comparison | Experiment UI compare-runs view |
# MAGIC | Classification metrics + confusion matrix | `mlflow.evaluate(model_type="classifier")` |
# MAGIC | Versioned UC registry | `mlflow.register_model()` with three-part name |
# MAGIC | Lineage (table → model → endpoint) | UC explorer Lineage tab |
# MAGIC | Promotion semantics | `@champion` / `@challenger` aliases |
# MAGIC | Scale-to-zero serverless serving | one MCP call → REST endpoint |
# MAGIC
# MAGIC **Next:** Part 2 — GenAI tracing + LLM-judge eval on the legal-doc-search agent.
