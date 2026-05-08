# Databricks notebook source
# MAGIC %md
# MAGIC # 01 — Load CUAD corpus into UC Volume
# MAGIC
# MAGIC Downloads the [CUAD v1 dataset](https://zenodo.org/record/4595826) (510 commercial contract PDFs, hand-annotated by The Atticus Project) and lands them in the `raw_docs` volume so the SDP pipeline can pick them up.
# MAGIC
# MAGIC **Run once.** Idempotent — re-running skips PDFs already present.

# COMMAND ----------

CATALOG = "legal_demo"
SCHEMA = "legal_doc_search"
VOLUME = "raw_docs"
VOLUME_PATH = f"/Volumes/{CATALOG}/{SCHEMA}/{VOLUME}"

# COMMAND ----------

# MAGIC %pip install -q requests
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

import os, io, zipfile, requests, time

# CUAD v1 from Zenodo (the official mirror published by The Atticus Project)
CUAD_URL = "https://zenodo.org/record/4595826/files/CUAD_v1.zip"

# COMMAND ----------

# MAGIC %md
# MAGIC ## Download the CUAD zip to a tmp path on the cluster

# COMMAND ----------

tmp_zip = "/tmp/cuad_v1.zip"
if not os.path.exists(tmp_zip):
    print(f"Downloading {CUAD_URL} ...")
    r = requests.get(CUAD_URL, stream=True, timeout=300)
    r.raise_for_status()
    total = int(r.headers.get("content-length", 0))
    written = 0
    with open(tmp_zip, "wb") as f:
        for chunk in r.iter_content(chunk_size=1024 * 1024):
            f.write(chunk)
            written += len(chunk)
    print(f"Downloaded {written/1e6:.1f} MB")
else:
    print(f"Already downloaded: {tmp_zip} ({os.path.getsize(tmp_zip)/1e6:.1f} MB)")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Extract PDFs and copy to the UC Volume
# MAGIC The CUAD zip layout is `CUAD_v1/full_contract_pdf/<Category>/<contract>.pdf` — we flatten everything into the volume root, prefixing the filename with the category so the doc class is recoverable downstream if we want it.

# COMMAND ----------

import shutil

target_dir = f"{VOLUME_PATH}/cuad"
os.makedirs(target_dir, exist_ok=True)

uploaded, skipped, errors = 0, 0, 0
with zipfile.ZipFile(tmp_zip, "r") as zf:
    pdf_members = [m for m in zf.namelist() if m.lower().endswith(".pdf") and "full_contract_pdf" in m]
    print(f"Found {len(pdf_members)} PDFs in the archive")
    for m in pdf_members:
        # Path looks like: CUAD_v1/full_contract_pdf/Affiliate_Agreements/2THEMART... .pdf
        parts = m.split("/")
        try:
            category_idx = parts.index("full_contract_pdf")
            category = parts[category_idx + 1] if category_idx + 1 < len(parts) else "Unknown"
        except ValueError:
            category = "Unknown"
        original_name = parts[-1]
        # Sanitize and prefix with category for readability
        safe_category = category.replace(" ", "_")
        target_name = f"{safe_category}__{original_name}".replace(" ", "_")
        target_path = f"{target_dir}/{target_name}"
        if os.path.exists(target_path):
            skipped += 1
            continue
        try:
            with zf.open(m) as src, open(target_path, "wb") as dst:
                shutil.copyfileobj(src, dst)
            uploaded += 1
        except Exception as e:
            print(f"ERROR copying {m}: {e}")
            errors += 1

print(f"\nUploaded: {uploaded}, Skipped (already present): {skipped}, Errors: {errors}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Verify

# COMMAND ----------

files = dbutils.fs.ls(target_dir)
print(f"Total files in {target_dir}: {len(files)}")
print(f"Sample of 5: {[f.name for f in files[:5]]}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Done
# MAGIC PDFs are in `<VOLUME>/cuad/`. The SDP pipeline will ingest from this path (recursive). For the live demo moment on Tuesday, drop any contract PDF from your laptop into the volume root or `cuad/` — the file-arrival trigger will fire the Lakeflow Job within ~1 min.