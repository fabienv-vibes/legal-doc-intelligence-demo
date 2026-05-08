# Databricks notebook source
# MAGIC %md
# MAGIC # Bootstrap: register prompts + scorers into the MLflow Prompt Registry / experiment
# MAGIC
# MAGIC One-shot setup notebook. Run before the demo. Registers:
# MAGIC
# MAGIC 1. Two **system prompts** (baseline + cite-aware) under a single UC-namespaced prompt with aliases `@baseline` / `@production`.
# MAGIC 2. Five **scorers** (`Safety`, `Correctness`, `Guidelines`, `RetrievalGroundedness`, custom `legal_citation`) under the demo experiment, ready to be turned on as production monitors.
# MAGIC
# MAGIC After this runs, both show up as first-class registry/monitoring objects in the experiment UI.

# COMMAND ----------

# MAGIC %pip install -q --upgrade "mlflow[databricks]>=3.1.0"
# MAGIC %restart_python

# COMMAND ----------

import mlflow
from mlflow import MlflowClient
from mlflow.entities import Feedback
from mlflow.genai.scorers import (
    Correctness,
    Guidelines,
    RetrievalGroundedness,
    Safety,
    scorer,
)

CATALOG = "legal_demo"
SCHEMA = "legal_doc_search"
PROMPT_NAME = f"{CATALOG}.{SCHEMA}.legal_doc_search_system"
EXPERIMENT = "/Users/<your-email>/legal_doc_search_mlflow_demo"  # path under your workspace user folder

mlflow.set_experiment(EXPERIMENT)
client = MlflowClient()

V1_TEMPLATE = (
    "You are a legal contract assistant. Answer questions using ONLY the provided "
    "context excerpts from legal contracts. If the context is insufficient, say so."
)
V2_TEMPLATE = (
    "You are a legal contract assistant. Answer using ONLY the provided context. "
    "Always cite the contract title in your answer. When relevant, name the section, "
    "clause, or article from which the answer is drawn. If context is insufficient, say so."
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Register the two prompt versions

# COMMAND ----------

v1 = mlflow.genai.register_prompt(
    name=PROMPT_NAME,
    template=V1_TEMPLATE,
    commit_message="Baseline: minimal instructions, no citation requirement.",
    tags={"variant": "baseline", "demo": "legal_doc_search"},
)
print(f"v1 -> {v1.uri}  (version {v1.version})")

v2 = mlflow.genai.register_prompt(
    name=PROMPT_NAME,
    template=V2_TEMPLATE,
    commit_message="Cite-aware: require contract title + section/clause/article reference.",
    tags={"variant": "cite_in_prompt", "demo": "legal_doc_search"},
)
print(f"v2 -> {v2.uri}  (version {v2.version})")

# Promotion via aliases (mirrors UC Model Registry pattern).
client.set_prompt_alias(name=PROMPT_NAME, alias="baseline", version=v1.version)
client.set_prompt_alias(name=PROMPT_NAME, alias="production", version=v2.version)
print(f"@baseline   -> v{v1.version}")
print(f"@production -> v{v2.version}")

# Roundtrip check
assert mlflow.genai.load_prompt(f"prompts:/{PROMPT_NAME}@baseline").template == V1_TEMPLATE
assert mlflow.genai.load_prompt(f"prompts:/{PROMPT_NAME}@production").template == V2_TEMPLATE
print("Prompt roundtrip OK")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Define the custom legal_citation scorer
# MAGIC
# MAGIC For production monitoring, custom scorers must have inline imports (the scorer body is serialized).

# COMMAND ----------

@scorer
def legal_citation(outputs) -> "Feedback":
    """Pass if the response references a section/clause/article/paragraph anchor."""
    from mlflow.entities import Feedback as _Feedback
    text = (outputs.get("response") if isinstance(outputs, dict) else str(outputs)) or ""
    lowered = text.lower()
    anchors = ["section", "clause", "article", "paragraph", "schedule", "exhibit"]
    hits = [a for a in anchors if a in lowered]
    if hits:
        return _Feedback(value=True, rationale=f"Anchors found: {', '.join(hits)}")
    return _Feedback(value=False, rationale="No section/clause/article/paragraph reference in answer.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Register all 5 scorers under the experiment
# MAGIC
# MAGIC `register()` makes a scorer first-class in the experiment. They appear in the **Monitoring** tab. They are NOT started here — the demo can show "and to turn on production monitoring at 10% sample rate, it's one more `.start()` call".

# COMMAND ----------

scorers_to_register = [
    ("safety", Safety()),
    ("correctness", Correctness()),
    ("cites_contract_title", Guidelines(
        name="cites_contract_title",
        guidelines="The response must cite the contract title.",
    )),
    ("retrieval_groundedness", RetrievalGroundedness()),
    ("legal_citation", legal_citation),
]

registered_uris = []
for name, s in scorers_to_register:
    registered = s.register(name=name)
    registered_uris.append((name, registered))
    print(f"registered scorer: {name}")

print(f"\n{len(registered_uris)} scorers registered to experiment {EXPERIMENT}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Verify
# MAGIC
# MAGIC Confirm we can list both prompts and scorers from the registry.

# COMMAND ----------

from mlflow.genai.scorers import list_scorers

prompt_versions = client.search_prompt_versions(name=PROMPT_NAME)
print(f"Prompt {PROMPT_NAME}:")
for pv in prompt_versions:
    print(f"  v{pv.version} ({pv.tags.get('variant', '?')})")

print()
print("Registered scorers:")
for s in list_scorers():
    print(f"  {s.name}")
