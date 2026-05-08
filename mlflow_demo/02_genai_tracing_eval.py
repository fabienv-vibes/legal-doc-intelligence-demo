# Databricks notebook source
# MAGIC %md
# MAGIC # MLflow Demo · Part 2 — GenAI tracing + LLM-judge eval
# MAGIC
# MAGIC **Audience:** ML / MLOps engineers building GenAI agents.
# MAGIC
# MAGIC **What this shows:**
# MAGIC 1. **Auto-tracing** of an agent — every LLM call, retrieval, and tool execution captured with zero glue
# MAGIC 2. **LLM-as-judge evaluation** — `Safety`, `Correctness`, `Guidelines`, `RetrievalGroundedness` — and a **custom `@scorer`** that codifies a domain rule
# MAGIC 3. **Iteration loop** — change a prompt, re-evaluate, **diff the runs** in the MLflow UI side by side
# MAGIC
# MAGIC **Agent under test:** the legal-doc-search retrieval agent. VS HYBRID over `chunks_index` (6248 chunks of 510 CUAD contracts) → Llama 3.3 70B Instruct.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Setup

# COMMAND ----------

# MAGIC %pip install -q --upgrade "mlflow[databricks]>=3.1.0" databricks-vectorsearch databricks-sdk
# MAGIC %restart_python

# COMMAND ----------

import os
import mlflow
from mlflow.entities import Feedback
from mlflow.genai.scorers import (
    Guidelines,
    Correctness,
    RetrievalGroundedness,
    Safety,
    scorer,
)

CATALOG = "legal_demo"
SCHEMA = "legal_doc_search"
VS_ENDPOINT = os.environ.get("VS_ENDPOINT", "<your-vs-endpoint-name>")
VS_INDEX = f"{CATALOG}.{SCHEMA}.chunks_index"
LLM_ENDPOINT = "databricks-meta-llama-3-3-70b-instruct"
EXPERIMENT = "/Users/<your-email>/legal_doc_search_mlflow_demo"  # path under your workspace user folder
PROMPT_NAME = f"{CATALOG}.{SCHEMA}.legal_doc_search_system"

mlflow.set_experiment(EXPERIMENT)
print(f"Experiment: {EXPERIMENT}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Build the agent
# MAGIC
# MAGIC One Python module, three functions: `retrieve` (marked `span_type="RETRIEVER"` so `RetrievalGroundedness` works), `generate`, `agent`. The **`@mlflow.trace` decorators are the entire instrumentation surface** — no SDK config, no callbacks, no agent framework.

# COMMAND ----------

from databricks.vector_search.client import VectorSearchClient
from databricks.sdk import WorkspaceClient

vsc = VectorSearchClient(disable_notice=True)
w = WorkspaceClient()
oai = w.serving_endpoints.get_open_ai_client()

# Pre-load a doc_id -> (title, doc_class) map so retrieval results can be enriched in-process.
# Title is not indexed in chunks_for_vs; it lives on the gold doc table.
_doc_meta = {
    row["doc_id"]: {"title": row["title"], "doc_class": row["doc_class"]}
    for row in spark.table(f"{CATALOG}.{SCHEMA}.gold_documents_searchable")
    .select("doc_id", "title", "doc_class")
    .toPandas()
    .to_dict(orient="records")
}
print(f"Loaded {len(_doc_meta)} doc_id -> title entries")

# Load prompts from the MLflow Prompt Registry (registered by `_bootstrap.py`).
# Same alias-promotion pattern as UC Model Registry — promote a new version with
# `client.set_prompt_alias(name, alias, version)` and the agent picks it up.
PROMPT_V1 = mlflow.genai.load_prompt(f"prompts:/{PROMPT_NAME}@baseline")
PROMPT_V2 = mlflow.genai.load_prompt(f"prompts:/{PROMPT_NAME}@production")
SYSTEM_PROMPT_V1 = PROMPT_V1.template
SYSTEM_PROMPT_V2 = PROMPT_V2.template
print(f"Loaded @baseline v{PROMPT_V1.version} ({len(SYSTEM_PROMPT_V1)} chars) and @production v{PROMPT_V2.version} ({len(SYSTEM_PROMPT_V2)} chars) from registry")


@mlflow.trace(span_type="RETRIEVER")
def retrieve(query: str, top_k: int = 5):
    """Vector Search HYBRID retrieval over chunks_index."""
    results = vsc.get_index(endpoint_name=VS_ENDPOINT, index_name=VS_INDEX).similarity_search(
        query_text=query,
        columns=["chunk_id", "doc_id", "chunk_to_retrieve"],
        num_results=top_k,
        query_type="HYBRID",
    )
    rows = results.get("result", {}).get("data_array", [])
    cols = [c["name"] for c in results.get("manifest", {}).get("columns", [])]
    docs = [dict(zip(cols, row)) for row in rows]
    # Required shape for RetrievalGroundedness: list of {"page_content": str, "metadata": dict}
    out = []
    for d in docs:
        meta = _doc_meta.get(d.get("doc_id"), {})
        out.append({
            "page_content": d.get("chunk_to_retrieve", ""),
            "metadata": {
                "doc_id": d.get("doc_id"),
                "title": meta.get("title"),
                "doc_class": meta.get("doc_class"),
                "chunk_id": d.get("chunk_id"),
            },
        })
    return out


@mlflow.trace
def generate(query: str, retrieved: list, system_prompt: str) -> str:
    """Compose context + call Llama 3.3 70B."""
    context = "\n\n---\n\n".join(
        f"[{i + 1}] Title: {d['metadata']['title']}\n{d['page_content']}"
        for i, d in enumerate(retrieved)
    )
    user_msg = f"Context excerpts:\n{context}\n\nQuestion: {query}"
    resp = oai.chat.completions.create(
        model=LLM_ENDPOINT,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_msg},
        ],
        temperature=0.0,
        max_tokens=400,
    )
    return resp.choices[0].message.content


@mlflow.trace
def agent(query: str, system_prompt: str = SYSTEM_PROMPT_V1) -> dict:
    """Top-level: retrieve top-5 chunks then generate."""
    retrieved = retrieve(query, top_k=5)
    answer = generate(query, retrieved, system_prompt)
    return {"response": answer, "retrieved_titles": [d["metadata"]["title"] for d in retrieved]}

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Smoke-test the agent
# MAGIC
# MAGIC Run one query end-to-end. Open the **trace** in the cell output to walk the spans: `agent` → `retrieve` (RETRIEVER) → `generate` (CHAT_MODEL).

# COMMAND ----------

result = agent("What is the governing law of the Accuray distributor agreement?")
print("Answer:", result["response"][:400])
print("\nRetrieved titles:", result["retrieved_titles"][:3])

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Build the eval set
# MAGIC
# MAGIC 8 hand-curated questions over real CUAD contracts in the corpus. **Schema is critical:** `inputs` is unpacked as kwargs to `predict_fn`; `expectations.expected_facts` drives the `Correctness` scorer.

# COMMAND ----------

eval_data = [
    {
        "inputs": {"query": "What is the governing law of the Accuray distributor agreement?"},
        "expectations": {
            "expected_facts": ["Delaware"],
            "expected_response": "The Accuray distributor agreement is governed by the laws of Delaware.",
        },
    },
    {
        "inputs": {"query": "Who are the parties to the Aduro Biotech consulting agreement?"},
        "expectations": {
            "expected_facts": ["Aduro Biotech, Inc.", "IREYA B.V", "Andrea van Elsas"],
        },
    },
    {
        "inputs": {"query": "What type of agreement is the Allison Transmission cooperation agreement?"},
        "expectations": {
            "expected_facts": ["Collaboration Agreement"],
        },
    },
    {
        "inputs": {"query": "Does the Airtech franchise agreement contain a change-of-control clause?"},
        "expectations": {
            "expected_facts": ["yes", "change of control"],
        },
    },
    {
        "inputs": {"query": "What is the term length of the Airtech franchise agreement?"},
        "expectations": {
            "expected_facts": ["120 months", "10 years"],
        },
    },
    {
        "inputs": {"query": "When did the Armstrong Flooring intellectual property agreement become effective?"},
        "expectations": {
            "expected_facts": ["December 31, 2018", "2018-12-31"],
        },
    },
    {
        "inputs": {"query": "Which contracts are governed by Tennessee law?"},
        "expectations": {
            "expected_facts": ["Tennessee"],
        },
    },
    {
        "inputs": {"query": "Is the Joint Venture agreement between Collectible Concepts Group and Pivotal Self Service Tech governed by Pennsylvania law?"},
        "expectations": {
            "expected_facts": ["yes", "Pennsylvania", "Commonwealth of Pennsylvania"],
        },
    },
]
print(f"Eval set size: {len(eval_data)}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Define the custom legal-citation scorer
# MAGIC
# MAGIC Domain rule: "the answer should reference where in the contract the fact lives." Returns `Feedback` with a rationale so it shows up in the trace UI alongside the LLM-judge scorers.

# COMMAND ----------

@scorer
def legal_citation(outputs) -> Feedback:
    """Pass if the response references a section/clause/article/paragraph anchor."""
    text = (outputs.get("response") if isinstance(outputs, dict) else str(outputs)) or ""
    lowered = text.lower()
    anchors = ["section", "clause", "article", "paragraph", "schedule", "exhibit"]
    hits = [a for a in anchors if a in lowered]
    if hits:
        return Feedback(value=True, rationale=f"Anchors found: {', '.join(hits)}")
    return Feedback(value=False, rationale="No section/clause/article/paragraph reference in answer.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6. Predict function — must accept unpacked kwargs
# MAGIC
# MAGIC Critical contract: `mlflow.genai.evaluate` calls `predict_fn(**inputs)`. So the signature must be `def fn(query, ...)` not `def fn(inputs)`.

# COMMAND ----------

def predict_v1(query: str) -> dict:
    return agent(query, system_prompt=SYSTEM_PROMPT_V1)

def predict_v2(query: str) -> dict:
    return agent(query, system_prompt=SYSTEM_PROMPT_V2)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 7. Run baseline evaluation (system prompt v1)

# COMMAND ----------

scorers = [
    Safety(),
    Correctness(),
    Guidelines(name="cites_contract_title", guidelines="The response must cite the contract title."),
    RetrievalGroundedness(),
    legal_citation,
]

from mlflow import MlflowClient
_client = MlflowClient()

with mlflow.start_run(run_name="eval_v1_baseline") as run_v1:
    results_v1 = mlflow.genai.evaluate(
        data=eval_data,
        predict_fn=predict_v1,
        scorers=scorers,
    )
    # Link the prompt version to the run so it shows up in the Experiment > Prompts tab.
    _client.link_prompt_version_to_run(run_id=run_v1.info.run_id, prompt_version=PROMPT_V1)
print(f"\nBaseline run_id: {results_v1.run_id}")
print(f"\nBaseline metrics:")
for k, v in sorted(results_v1.metrics.items()):
    print(f"  {k}: {v}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 8. Iterate — re-run with the citation-aware prompt
# MAGIC
# MAGIC One-line change to the system prompt. **Don't edit any scorer or eval data.** Then compare runs in the MLflow Experiments UI.

# COMMAND ----------

with mlflow.start_run(run_name="eval_v2_cite_in_prompt") as run_v2:
    results_v2 = mlflow.genai.evaluate(
        data=eval_data,
        predict_fn=predict_v2,
        scorers=scorers,
    )
    _client.link_prompt_version_to_run(run_id=run_v2.info.run_id, prompt_version=PROMPT_V2)
print(f"\nCite-prompt run_id: {results_v2.run_id}")
print(f"\nCite-prompt metrics:")
for k, v in sorted(results_v2.metrics.items()):
    print(f"  {k}: {v}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 9. Compare runs side-by-side
# MAGIC
# MAGIC Open the experiment in the workspace UI:
# MAGIC 1. Select both runs
# MAGIC 2. Click **Compare**
# MAGIC 3. Sort by `legal_citation/mean` and `cites_contract_title/judge/mean`
# MAGIC
# MAGIC The diff is the punchline: **same eval set, same scorers, one-line prompt change, measurable lift on the rules that matter for legal answers.** That loop is the workflow Azure ML Studio doesn't have.

# COMMAND ----------

# Quick programmatic delta as a sanity check.
def metric_delta(v1, v2):
    return {k: round(v2[k] - v1[k], 3) for k in v1 if k in v2 and isinstance(v1[k], (int, float))}

delta = metric_delta(results_v1.metrics, results_v2.metrics)
print("Metric deltas (v2 - v1):")
for k, v in sorted(delta.items()):
    arrow = "↑" if v > 0 else ("↓" if v < 0 else "·")
    print(f"  {arrow} {k}: {v:+.3f}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## What we showed
# MAGIC
# MAGIC | Capability | Where it landed |
# MAGIC | --- | --- |
# MAGIC | Auto-tracing of agent execution | `@mlflow.trace` decorators only |
# MAGIC | Span-type semantics for retrieval | `@mlflow.trace(span_type="RETRIEVER")` |
# MAGIC | Built-in LLM-judge scorers | `Safety`, `Correctness`, `Guidelines`, `RetrievalGroundedness` |
# MAGIC | Custom domain scorer | `@scorer` returning `Feedback(value, rationale)` |
# MAGIC | Iteration loop | two runs, one prompt change, side-by-side diff in UI |
# MAGIC | Inference-table-ready production hooks | every trace persists; same scorers can run as production monitors via `Safety().register().start(...)` |
# MAGIC
# MAGIC **Production handoff (next step, not in this notebook):** register any of these scorers as a production monitor (`Safety().register(name=...).start(sampling_config=ScorerSamplingConfig(sample_rate=0.1))`) — they then run on a fraction of live agent traffic with no app-side changes.
