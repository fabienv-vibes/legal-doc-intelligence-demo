# Databricks notebook source
# MAGIC %md
# MAGIC # 03 — Refresh chunks_for_vs after pipeline run
# MAGIC Wired into the file-arrival Lakeflow Job. Runs after the SDP pipeline updates `gold_document_chunks` (a MATERIALIZED VIEW, which Vector Search Delta Sync can't source from directly), and refreshes the regular Delta table `chunks_for_vs` that the VS index syncs from.

# COMMAND ----------

# MAGIC %sql
# MAGIC CREATE OR REPLACE TABLE legal_demo.legal_doc_search.chunks_for_vs
# MAGIC TBLPROPERTIES (delta.enableChangeDataFeed = true)
# MAGIC AS SELECT * FROM legal_demo.legal_doc_search.gold_document_chunks;

# COMMAND ----------

count = spark.sql("SELECT count(*) AS n FROM legal_demo.legal_doc_search.chunks_for_vs").collect()[0]["n"]
print(f"chunks_for_vs now has {count} rows. VS index sync (CONTINUOUS mode) will pick this up automatically.")
