# Databricks notebook source
# MAGIC %md
# MAGIC # 04 — Curate a labeling subset and export a Label Studio manifest
# MAGIC
# MAGIC Demonstrates the data-curation team's workflow:
# MAGIC 1. **Filter** — pick a subset of `gold.documents_searchable` for a labeling job (e.g., all employment-style agreements with indemnification clauses).
# MAGIC 2. **Version** — write the subset as a versioned Delta table under `curated.*`. Use Delta time travel to roll back or compare versions.
# MAGIC 3. **Export** — emit a Label Studio `import.json` manifest into a UC Volume so the labeling team can pull it into their Label Studio instance.

# COMMAND ----------

CATALOG = "legal_demo"
SCHEMA = "legal_doc_search"
GOLD_TABLE = f"{CATALOG}.{SCHEMA}.gold_documents_searchable"
CURATED_TABLE = f"{CATALOG}.{SCHEMA}.curated_training_set_v3"
MANIFEST_VOLUME_PATH = f"/Volumes/{CATALOG}/{SCHEMA}/raw_docs/labelstudio_exports"

import os
os.makedirs(MANIFEST_VOLUME_PATH, exist_ok=True)

# COMMAND ----------

# MAGIC %md ## 1) Filter and write the curated subset

# COMMAND ----------

# MAGIC %sql
# MAGIC CREATE OR REPLACE TABLE legal_demo.legal_doc_search.curated_training_set_v3
# MAGIC TBLPROPERTIES (
# MAGIC   delta.enableChangeDataFeed = true,
# MAGIC   labeling.purpose = 'indemnification-extractor-v3',
# MAGIC   labeling.target = 'extract indemnification clauses',
# MAGIC   labeling.curator = current_user()
# MAGIC )
# MAGIC AS
# MAGIC SELECT
# MAGIC   doc_id,
# MAGIC   source_uri,
# MAGIC   title,
# MAGIC   doc_class,
# MAGIC   parties,
# MAGIC   effective_date,
# MAGIC   governing_law,
# MAGIC   has_indemnification,
# MAGIC   has_termination_for_cause
# MAGIC FROM legal_demo.legal_doc_search.gold_documents_searchable
# MAGIC WHERE has_indemnification = true
# MAGIC   AND doc_class IN ('Service Agreement', 'Consulting Agreement', 'Maintenance Agreement', 'Outsourcing Agreement')
# MAGIC ORDER BY effective_date DESC NULLS LAST;

# COMMAND ----------

# MAGIC %sql
# MAGIC -- Show what landed and the version history (Delta time travel)
# MAGIC SELECT count(*) AS curated_n FROM legal_demo.legal_doc_search.curated_training_set_v3;

# COMMAND ----------

# MAGIC %sql
# MAGIC DESCRIBE HISTORY legal_demo.legal_doc_search.curated_training_set_v3;

# COMMAND ----------

# MAGIC %md ## 2) Build the Label Studio import manifest
# MAGIC
# MAGIC Label Studio's "tasks" import format expects a JSON array, one object per task. Each task has `data` (whatever the labeling UI consumes) and optional `meta` (passthrough metadata).
# MAGIC
# MAGIC We emit one task per curated doc with `data.pdf_url` (UC Volume path), the title, and `meta` carrying the gold metadata Label Studio annotators can filter on.

# COMMAND ----------

import json

rows = spark.sql(f"""
    SELECT
      doc_id,
      source_uri,
      title,
      doc_class,
      parties,
      cast(effective_date AS string) AS effective_date,
      governing_law,
      has_indemnification,
      has_termination_for_cause
    FROM {CURATED_TABLE}
""").collect()

tasks = []
for r in rows:
    tasks.append({
        "data": {
            "doc_id": r["doc_id"],
            "title": r["title"],
            "pdf_url": r["source_uri"],
        },
        "meta": {
            "doc_class": r["doc_class"],
            "parties": list(r["parties"]) if r["parties"] else [],
            "effective_date": r["effective_date"],
            "governing_law": r["governing_law"],
            "has_indemnification": r["has_indemnification"],
            "has_termination_for_cause": r["has_termination_for_cause"],
        },
    })

manifest_path = f"{MANIFEST_VOLUME_PATH}/training_set_v3.import.json"
with open(manifest_path, "w") as f:
    json.dump(tasks, f, indent=2)

print(f"Wrote {len(tasks)} tasks to {manifest_path}")
print("\nFirst task preview:")
print(json.dumps(tasks[0] if tasks else {}, indent=2))

# COMMAND ----------

# MAGIC %md ## 3) Validate the manifest schema
# MAGIC
# MAGIC Label Studio expects a JSON array where each element has a top-level `data` object. We sanity-check that here.

# COMMAND ----------

with open(manifest_path) as f:
    parsed = json.load(f)

assert isinstance(parsed, list), "Manifest must be a JSON array"
assert all(isinstance(t, dict) and "data" in t for t in parsed), "Each task must be an object with a 'data' key"
assert all(isinstance(t.get("data", {}).get("pdf_url", ""), str) for t in parsed), "Each data must have a string pdf_url"
print(f"Manifest schema OK — {len(parsed)} tasks, all have data.pdf_url")

# COMMAND ----------

# MAGIC %md ## 4) Demo time travel — show how a past curated set is reproducible

# COMMAND ----------

# MAGIC %sql
# MAGIC -- If we re-curate later with different criteria, we still recover this version exactly.
# MAGIC -- (Run this AFTER doing a CREATE OR REPLACE again with different filters)
# MAGIC SELECT count(*) AS v0_count
# MAGIC FROM legal_demo.legal_doc_search.curated_training_set_v3 VERSION AS OF 0;
