# Intelligent Legal Document Processing — Databricks Demo

End-to-end legal document intelligence on Databricks: AI-driven document parsing, classification, entity extraction, hybrid search, and analytical Q&A — built on Unity Catalog, Spark Declarative Pipelines, AI Functions, Vector Search, Genie, AI/BI Dashboards, and Databricks Apps.

Uses the public **CUAD v1** dataset (510 commercial contracts, hand-annotated by The Atticus Project) so you can run it end-to-end without supplying your own corpus.

## What's in here

```
UC Volume: raw_docs/cuad/  (510 CUAD contract PDFs)
        │
        ▼  Lakeflow Job (file-arrival trigger) → SDP serverless pipeline
        │
   bronze.bronze_documents_raw       (Auto Loader, binaryFile)
        │  ai_parse_document(content, map('version', '2.0'))
        ▼
   silver.silver_documents_parsed    (VARIANT parsed + assembled full_text)
        │
        ├─▶  ai_classify  →  silver_document_classification (doc_class)
        ├─▶  ai_extract   →  silver_document_metadata (parties, dates, governing law, clause flags)
        └─▶  ai_prep_search → silver_document_chunks_raw (VARIANT chunks)
                                                  │
                                                  ▼
   gold.gold_documents_searchable    (one row per doc, all metadata)
   gold.gold_document_chunks         (one row per chunk, source for VS HYBRID index)
        │
        ├─▶  Vector Search HYBRID index  →  vector_search() in dashboard + app
        ├─▶  Genie space                  →  NL exploration over metadata
        ├─▶  AI/BI dashboard              →  search box + facets + corpus charts
        └─▶  Databricks App (Streamlit)   →  curator UI: cards · filters · PDF preview · Genie chat

   curated.curated_training_set_v3   (Delta, versioned, exported as Label Studio JSON manifest)
```

## Repository layout

```
legal-doc-intelligence-demo/
  01_load_corpus.py          Download CUAD v1 → UC Volume
  02_pipeline.py             SDP pipeline source (bronze/silver/gold + AI Functions)
  03_refresh_vs_source.py    CTAS refresh task for VS Delta-Sync
  04_curate_and_export.py    Curated subset + Label Studio export
  dashboard.json             AI/BI dashboard definition (import via Lakeview)
  app/                       Streamlit Curator app (deploys as a Databricks App)
    app.py                   Main Streamlit UI
    app.yaml                 Databricks Apps manifest (configure your workspace here)
    styles.css               Brand-locked theming (databricks-impeccable)
    requirements.txt
    probe.py                 Connectivity probe for VS / Volume / Genie
  mlflow_demo/               Optional MLflow 3 demo (classic ML + GenAI tracing/eval)
    01_classic_ml.py
    02_genai_tracing_eval.py
    _bootstrap.py
  auth-drive.sh              (optional) Drive auth helper if pulling brand assets
```

## Prerequisites

- A Databricks workspace with Unity Catalog enabled
- A serverless SQL warehouse
- A Vector Search endpoint
- Account-level **AI Gateway / serverless model serving** access for the embedded Llama 3.3 70B endpoint (used by `mlflow_demo/02_genai_tracing_eval.py`)
- Permission to create catalogs/schemas, or an existing catalog you'll deploy into
- Python 3.10+ if running anything outside the workspace

## Configure your workspace

Pick a catalog where you want everything to land. The default name used throughout the code is `legal_demo`. If you use something different, update the `CATALOG` constant at the top of:

- `01_load_corpus.py`
- `02_pipeline.py` (also `VOLUME_PATH`)
- `03_refresh_vs_source.py`
- `04_curate_and_export.py`
- `mlflow_demo/_bootstrap.py`, `01_classic_ml.py`, `02_genai_tracing_eval.py`

The schema name `legal_doc_search` is generic and can be left as-is.

For the Streamlit app, edit `app/app.yaml` and replace each `<REPLACE_WITH_*>` placeholder with values from your workspace:

| Variable | Where to find it |
|---|---|
| `VS_ENDPOINT_NAME` | Vector Search endpoint name (Workspace UI → Compute → Vector Search) |
| `VS_INDEX_NAME` | FQN of the chunks index, e.g. `legal_demo.legal_doc_search.chunks_index` |
| `GOLD_DOCUMENTS_TABLE` | FQN of the gold doc table, e.g. `legal_demo.legal_doc_search.gold_documents_searchable` |
| `WAREHOUSE_HTTP_PATH` | SQL warehouse → Connection details → HTTP Path |
| `GENIE_SPACE_ID` | 32-char hex id from the Genie space URL |
| `DATABRICKS_WAREHOUSE_ID` | The id segment after `/warehouses/` in `WAREHOUSE_HTTP_PATH` |

The MLflow demo's `EXPERIMENT` constant uses a path under `/Users/<your-email>/...` — replace `<your-email>` with the user/SP that will own the experiment.

## Provisioning sequence

1. Create the catalog and schema (or use an existing catalog):
   ```sql
   CREATE CATALOG IF NOT EXISTS legal_demo;
   CREATE SCHEMA  IF NOT EXISTS legal_demo.legal_doc_search;
   CREATE VOLUME  IF NOT EXISTS legal_demo.legal_doc_search.raw_docs;
   ```
2. Run `01_load_corpus.py` once to download CUAD and upload all 510 PDFs to the volume.
3. Create a serverless SDP pipeline pointing at `02_pipeline.py`. Schema target: `legal_demo.legal_doc_search`. Mode: triggered. Run a full refresh — it will produce bronze, silver, and gold tables.
4. CTAS the VS source table:
   ```sql
   CREATE OR REPLACE TABLE legal_demo.legal_doc_search.chunks_for_vs
   TBLPROPERTIES (delta.enableChangeDataFeed = true)
   AS SELECT * FROM legal_demo.legal_doc_search.gold_document_chunks;
   ```
   (Vector Search Delta-Sync can't source directly from a materialized view, hence the CTAS.)
5. Create a Vector Search HYBRID index on `chunks_for_vs`. Embedding model: `databricks-bge-large-en`. Sync mode: CONTINUOUS.
6. Create a Lakeflow Job with two tasks: `run_pipeline` → `refresh_vs_source` (runs `03_refresh_vs_source.py`). Add a file-arrival trigger on `/Volumes/legal_demo/legal_doc_search/raw_docs/`.
7. Create a Genie space targeting `legal_demo.legal_doc_search.gold_documents_searchable`. Optionally add example questions and a few SQL example queries.
8. Import `dashboard.json` as an AI/BI Lakeview dashboard.
9. Deploy the Streamlit Curator app:
   ```bash
   cd app/
   # Edit app.yaml — replace all <REPLACE_*> placeholders
   databricks apps create legal-doc-search-app --source-code-path .
   ```

## Demo flow (≈50 min content + 25 min Q&A)

1. **Frame the problem (3 min)** — Legal docs in object storage, curators flying blind. Two callouts: "one pipeline, two critical use cases (search + entity extraction)" and "this is upstream training-data prep on a public corpus."
2. **Ingest + parse (8 min)** — Walk the SDP pipeline DAG. Open `silver_documents_parsed`, show the VARIANT structure for one doc. **Live moment:** drop a fresh PDF into the volume → file-arrival trigger fires the Lakeflow Job → pipeline runs → new row in gold within ~1–2 min.
3. **Classify + extract (8 min)** — `silver_document_classification` (ai_classify on 20-class CUAD taxonomy), `silver_document_metadata` (ai_extract on parties/date/governing law/clause flags). Spot-check vs. CUAD's ground-truth folder names.
4. **Search via dashboard (12 min)** — Open `Legal Doc Search` dashboard. Type "indemnification clause" → ranked results from `vector_search()` HYBRID, joined to gold for display. Apply facet filters. Show corpus health charts.
5. **Search via Genie (8 min)** — Analytical questions: *"how many service agreements signed in 2023 are governed by NY law?"*, *"top 10 governing-law jurisdictions by doc count"*, *"average term length by doc class"*.
6. **Curate + version + export (8 min)** — Open `04_curate_and_export.py`. Time-travel demo with `DESCRIBE HISTORY`. Export Label Studio JSON manifest.
7. **Lineage + reproducibility (3 min)** — UC lineage view: raw PDFs → silver → gold → curated.

## Curator app — what it shows

A Streamlit Databricks App on top of the same Vector Search HYBRID index + Genie space. Three columns:

- **Left (sidebar):** facet filters — Document class, Governing law, "Has indemnification" toggle, "Has change-of-control" toggle.
- **Center:** result cards — title, doc class · governing law · parties · date, matched snippet (Lava 600 underline on query terms), score in DM Mono. Click "Select" to load detail.
- **Right:** detail panel — document metadata, parties pills, clause flags, expandable PDF preview (first 2 pages) with **"Open full-screen"** button → modal dialog with full-size PDF, Genie chat panel for analytical questions over the corpus.

**Corpus stats strip** under the header: contracts indexed · document classes · governing-law jurisdictions · CUAD contract corpus.

**Brand:** locked to `databricks-impeccable` rules. DM Sans 400/500/700 + DM Mono via Google Fonts CDN, Lava 600 #FF3621 (10% accent only), Navy 900 #0B2026, Light #F9F7F4. No left-stripe borders, no gradient text, no orange overuse.

### App demo prompts

Drop these in the search box:
- `indemnification clause` → top score ~0.80
- `change of control provision`
- `term of three years` (free-form prose, exercises HYBRID's BM25 leg)

Genie panel (analytical, doesn't need a result selected):
- "How many Service Agreements signed in 2023 are governed by New York law?"
- "Top 5 governing-law jurisdictions by document count" → Delaware ~81, California ~35, New York ~33, Texas ~16, Florida ~12
- Follow-ups reuse the conversation context (e.g. "What about California instead?")

### App live cycle (drop a PDF → visible in app)

Same as the dashboard: file-arrival trigger → SDP pipeline → refresh `chunks_for_vs` → VS CONTINUOUS sync re-embeds → search the app for a phrase from the new doc. Total: ~2–3 min.

## End-to-end live moment (drop a PDF → visible in dashboard)

1. Drop a contract PDF into `/Volumes/legal_demo/legal_doc_search/raw_docs/cuad/`.
2. File-arrival trigger fires (≤1 min).
3. Lakeflow Job runs:
   - Task 1 — SDP pipeline runs incrementally (~30–60s).
   - Task 2 — `refresh_vs_source` CTAS (~10s).
4. VS index (CONTINUOUS sync) picks up the new chunks (~30–60s).
5. Refresh the dashboard or app: search a phrase from the new doc → it appears.

Total live cycle: ~2–3 min.

## SQL prompts to use during the demo

**Dashboard search box examples:**
- `indemnification clause`
- `termination for cause`
- `intellectual property assignment`
- `change of control`

**Genie analytical questions:**
- "How many Service Agreements signed in 2023 are governed by New York law?"
- "What's the average term length by document class?"
- "Show the top 10 governing-law jurisdictions by document count."
- "Which document class has the highest rate of indemnification clauses?"

**Curated subset filter examples:**
- `WHERE has_indemnification AND doc_class IN ('Service Agreement','Consulting Agreement','Maintenance Agreement','Outsourcing Agreement')`
- `WHERE has_change_of_control AND term_length_months > 24`
- `WHERE governing_law = 'Delaware' AND has_termination_for_cause`

## Optional: MLflow 3 GenAI demo

`mlflow_demo/` contains a separate ~1-hour demo focused on MLflow:

- **`_bootstrap.py`** — One-shot setup. Registers two prompt versions (baseline + cite-aware) to UC Prompt Registry, registers 5 scorers (Safety, Correctness, Guidelines, RetrievalGroundedness, custom `legal_citation`).
- **`01_classic_ml.py`** — sklearn doc-class classifier on `gold_documents_searchable`. Trains LR + RF, registers both to UC, sets `@champion`/`@challenger` aliases. Deploys to a CPU scale-to-zero Model Serving endpoint.
- **`02_genai_tracing_eval.py`** — ChatAgent over the VS HYBRID index + Llama 3.3 70B. Loads prompts from registry. Two eval runs comparing baseline vs cite-aware prompt; quantifies lift on `legal_citation` and `cites_contract_title` scorers.

Reuses the same gold table, VS index, and Genie space from the main pipeline above.

## Known constraints / gotchas

- **`ai_classify` capped at 20 labels.** CUAD's 26 categories are collapsed to 20 (Reseller→Distributor, Outsourcing→Service, Promotion+Sponsorship→Marketing, Transportation→Supply, Endorsement→Other).
- **`ai_extract` does not accept an `instructions` map.** Hint phrasing is baked into the field names themselves (`contains_indemnification_clause` rather than `indemnification`).
- **`ai_extract` returns `STRUCT<…STRING>`.** Cast/parse downstream. Parties is a string we split on `,` / `;` (or `from_json` if it comes back as a JSON array literal).
- **VARIANT can't be referenced in a correlated subquery.** Cast to a typed `array<struct<…>>` first, then use higher-order functions (`filter`/`transform`/`array_join`) inline.
- **`vector_search()` SQL function preview:** no `filters_json`/`columns` parameters; max `num_results=100`. Filter facets in the outer query via JOIN to gold.
- **VS Delta-Sync source:** Vector Search index can't source from a materialized view. CTAS the gold MV into a regular Delta table (`chunks_for_vs`) and point the index at that.
- **File-arrival trigger latency:** ~1 min polling cadence by default. Faster file events require MANAGE on the external location.

## License

Apache 2.0. See `LICENSE`.

CUAD v1 dataset is provided by The Atticus Project under CC BY 4.0.
