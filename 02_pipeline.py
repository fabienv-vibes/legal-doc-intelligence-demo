# Databricks notebook source
# MAGIC %md
# MAGIC # Legal Doc Search — SDP pipeline source
# MAGIC
# MAGIC Bronze (Auto Loader binaryFile) → Silver (ai_parse_document, ai_classify, ai_extract, ai_prep_search) → Gold (searchable wide table + chunks).
# MAGIC
# MAGIC Attached to a serverless SDP pipeline targeting `<your-catalog>.legal_doc_search`.

# COMMAND ----------

import dlt

VOLUME_PATH = "/Volumes/legal_demo/legal_doc_search/raw_docs/"

# ai_classify is capped at 20 labels. We collapse a few CUAD categories that
# would otherwise eat slots: Reseller→Distributor, Outsourcing→Service,
# Promotion+Sponsorship→Marketing, Transportation→Supply, Endorsement→Other.
CUAD_DOC_CLASSES = [
    "Affiliate Agreement", "Agency Agreement", "Co-Branding Agreement",
    "Collaboration Agreement", "Consulting Agreement", "Development Agreement",
    "Distributor Agreement", "Franchise Agreement", "Hosting Agreement",
    "IP Agreement", "Joint Venture Agreement", "License Agreement",
    "Maintenance Agreement", "Manufacturing Agreement", "Marketing Agreement",
    "Non-Compete Agreement", "Service Agreement", "Strategic Alliance Agreement",
    "Supply Agreement", "Other",
]
assert len(CUAD_DOC_CLASSES) <= 20, "ai_classify max 20 labels"
DOC_CLASSES_SQL = "array(" + ", ".join(f"'{c}'" for c in CUAD_DOC_CLASSES) + ")"

# ai_extract takes only field names; no instructions map (only 'version' option supported).
# We bake meaning into the field names themselves so the LLM extracts the right thing.
EXTRACT_FIELDS_SQL = """array(
    'parties_named_in_contract',
    'effective_date_iso',
    'governing_law_jurisdiction',
    'contract_term_in_months',
    'contains_indemnification_clause',
    'contains_termination_for_cause_clause',
    'contains_change_of_control_clause'
)"""

# COMMAND ----------

# MAGIC %md ## Bronze — Auto Loader on UC Volume (binary PDFs)

# COMMAND ----------

@dlt.table(
    name="bronze_documents_raw",
    comment="Raw legal PDFs ingested from the raw_docs UC Volume via Auto Loader.",
)
def bronze_documents_raw():
    return (
        spark.readStream.format("cloudFiles")
        .option("cloudFiles.format", "binaryFile")
        .option("cloudFiles.includeExistingFiles", "true")
        .option("pathGlobFilter", "*.pdf")
        .load(VOLUME_PATH)
        .selectExpr(
            "md5(path) AS doc_id",
            "path AS source_uri",
            "modificationTime AS ingested_at",
            "length AS file_size_bytes",
            "content",
        )
    )

# COMMAND ----------

# MAGIC %md ## Silver — parse with ai_parse_document and extract full text

# COMMAND ----------

@dlt.table(
    name="silver_documents_parsed",
    comment="ai_parse_document VARIANT output. Includes a flattened full_text column built from text/title/section_header/caption elements.",
)
def silver_documents_parsed():
    # We can't put the parsed VARIANT in a correlated subquery (Spark won't correlate on VARIANT).
    # Instead, cast parsed:document:elements to a typed ARRAY<STRUCT<...>> and use inline higher-order
    # functions (filter + transform + array_join) to assemble full_text in one pass.
    return spark.sql(r"""
        WITH bronze AS (
          SELECT
            doc_id,
            source_uri,
            ingested_at,
            file_size_bytes,
            replace(regexp_extract(source_uri, '/cuad/([^_]+(?:_[A-Z][a-z]+)*?)__', 1), '_', ' ') AS category_from_filename,
            ai_parse_document(content, map('version', '2.0')) AS parsed
          FROM STREAM(LIVE.bronze_documents_raw)
        )
        SELECT
          doc_id,
          source_uri,
          ingested_at,
          file_size_bytes,
          category_from_filename,
          parsed,
          array_join(
            transform(
              filter(
                cast(parsed:document:elements AS array<struct<type: string, content: string>>),
                e -> e.type IN ('text', 'title', 'section_header', 'caption')
              ),
              e -> e.content
            ),
            char(10)
          ) AS full_text
        FROM bronze
    """)

# COMMAND ----------

# MAGIC %md ## Silver — classification (ai_classify) and metadata extraction (ai_extract)

# COMMAND ----------

@dlt.table(
    name="silver_document_classification",
    comment="ai_classify into CUAD doc-class taxonomy.",
)
def silver_document_classification():
    return spark.sql(f"""
        SELECT
          doc_id,
          source_uri,
          ai_classify(substring(full_text, 1, 32000), {DOC_CLASSES_SQL}) AS doc_class
        FROM LIVE.silver_documents_parsed
        WHERE full_text IS NOT NULL AND length(full_text) > 100
    """)

@dlt.table(
    name="silver_document_metadata",
    comment="ai_extract structured metadata (parties, dates, governing law, clause flags). ai_extract returns STRUCT<...> with all values as STRING; we cast/parse here.",
)
def silver_document_metadata():
    return spark.sql(f"""
        WITH src AS (
          SELECT
            doc_id,
            source_uri,
            ai_extract(
              substring(full_text, 1, 32000),
              {EXTRACT_FIELDS_SQL}
            ) AS extracted
          FROM LIVE.silver_documents_parsed
          WHERE full_text IS NOT NULL AND length(full_text) > 100
        )
        SELECT
          doc_id,
          source_uri,
          -- ai_extract returns parties as a single STRING; split on common separators.
          CASE
            WHEN nullif(extracted.parties_named_in_contract, '') IS NULL THEN cast(NULL AS array<string>)
            WHEN extracted.parties_named_in_contract LIKE '[%' THEN
              try_cast(from_json(extracted.parties_named_in_contract, 'array<string>') AS array<string>)
            ELSE
              transform(split(extracted.parties_named_in_contract, '[,;]\\\\s*'), x -> trim(x))
          END                                                            AS parties,
          try_cast(extracted.effective_date_iso AS date)                 AS effective_date,
          nullif(extracted.governing_law_jurisdiction, '')               AS governing_law,
          try_cast(extracted.contract_term_in_months AS int)             AS term_length_months,
          try_cast(extracted.contains_indemnification_clause AS boolean)        AS has_indemnification,
          try_cast(extracted.contains_termination_for_cause_clause AS boolean)  AS has_termination_for_cause,
          try_cast(extracted.contains_change_of_control_clause AS boolean)      AS has_change_of_control
        FROM src
    """)

# COMMAND ----------

# MAGIC %md ## Silver — chunks via ai_prep_search

# COMMAND ----------

@dlt.table(
    name="silver_document_chunks_raw",
    comment="ai_prep_search VARIANT output. One row per doc; chunks are nested in document.contents[].",
)
def silver_document_chunks_raw():
    return spark.sql("""
        SELECT
          doc_id,
          source_uri,
          ai_prep_search(parsed) AS prepped
        FROM LIVE.silver_documents_parsed
        WHERE parsed IS NOT NULL
    """)

# COMMAND ----------

# MAGIC %md ## Gold — searchable wide table + flattened chunks

# COMMAND ----------

@dlt.table(
    name="gold_documents_searchable",
    comment="Wide doc-level table for dashboard, Genie, and curated subsets.",
    table_properties={"delta.enableChangeDataFeed": "true"},
)
def gold_documents_searchable():
    return spark.sql("""
        SELECT
          p.doc_id,
          p.source_uri,
          p.ingested_at,
          p.file_size_bytes,
          p.category_from_filename,
          -- title = basename minus .pdf extension, minus category prefix (e.g. 'Strategic_Alliance__'), with underscores replaced by spaces
          regexp_replace(
            regexp_replace(
              regexp_replace(
                regexp_replace(p.source_uri, '.*/', ''),
                '\\\\.[Pp][Dd][Ff]$', ''
              ),
              '^[A-Za-z][A-Za-z_]*__', ''
            ),
            '_', ' '
          ) AS title,
          c.doc_class,
          m.parties,
          m.effective_date,
          m.governing_law,
          m.term_length_months,
          coalesce(m.has_indemnification, false)        AS has_indemnification,
          coalesce(m.has_termination_for_cause, false)  AS has_termination_for_cause,
          coalesce(m.has_change_of_control, false)      AS has_change_of_control
        FROM LIVE.silver_documents_parsed p
        LEFT JOIN LIVE.silver_document_classification c USING (doc_id)
        LEFT JOIN LIVE.silver_document_metadata m USING (doc_id)
    """)

@dlt.table(
    name="gold_document_chunks",
    comment="One row per chunk. Source for the Vector Search HYBRID index. PK = chunk_id, embedding source = chunk_to_embed.",
    table_properties={"delta.enableChangeDataFeed": "true"},
)
def gold_document_chunks():
    # Same approach: cast the VARIANT chunk array to a typed array first, then explode with LATERAL VIEW.
    return spark.sql("""
        WITH src AS (
          SELECT
            doc_id,
            source_uri,
            cast(prepped:document:contents AS array<struct<chunk_id: string, chunk_position: int, chunk_to_retrieve: string, chunk_to_embed: string>>) AS chunks
          FROM LIVE.silver_document_chunks_raw
        )
        SELECT
          src.doc_id,
          src.source_uri,
          chunk.chunk_id,
          chunk.chunk_position,
          chunk.chunk_to_retrieve,
          chunk.chunk_to_embed
        FROM src
        LATERAL VIEW explode(src.chunks) AS chunk
        WHERE chunk.chunk_to_embed IS NOT NULL AND length(chunk.chunk_to_embed) > 0
    """)
