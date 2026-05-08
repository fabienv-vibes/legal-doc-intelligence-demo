"""Connectivity probe — run before deploying the Streamlit app to make sure
all four backend integrations work from your environment.

Validates: VS get_index, similarity_search, Volume files.download, Genie start_conversation.
All four must pass before deploying.

Usage:
    export DATABRICKS_CONFIG_PROFILE=<your-profile>
    export VS_ENDPOINT=<your-vs-endpoint>
    export VS_INDEX=<your-catalog>.legal_doc_search.chunks_index
    export GENIE_SPACE_ID=<your-genie-space-id>
    export SAMPLE_VOLUME_PATH=/Volumes/<your-catalog>/legal_doc_search/raw_docs/cuad/<some-file>.pdf
    python probe.py
"""
import os
import sys

VS_ENDPOINT = os.environ.get("VS_ENDPOINT", "<set-VS_ENDPOINT-env-var>")
VS_INDEX = os.environ.get("VS_INDEX", "<set-VS_INDEX-env-var>")
GENIE_SPACE_ID = os.environ.get("GENIE_SPACE_ID", "<set-GENIE_SPACE_ID-env-var>")
SAMPLE_VOLUME_PATH = os.environ.get(
    "SAMPLE_VOLUME_PATH", "<set-SAMPLE_VOLUME_PATH-env-var>"
)


def step(name):
    def deco(fn):
        def wrapper(*args, **kwargs):
            print(f"\n[{name}] starting...")
            try:
                result = fn(*args, **kwargs)
                print(f"[{name}] OK")
                return result
            except Exception as e:
                print(f"[{name}] FAIL: {type(e).__name__}: {e}")
                raise
        return wrapper
    return deco


@step("1/4 VS get_index")
def probe_vs_index():
    from databricks.vector_search.client import VectorSearchClient
    from databricks.sdk import WorkspaceClient
    w = WorkspaceClient()
    token = w.config.authenticate().get("Authorization", "").replace("Bearer ", "")
    vsc = VectorSearchClient(
        workspace_url=w.config.host,
        personal_access_token=token,
        disable_notice=True,
    )
    idx = vsc.get_index(endpoint_name=VS_ENDPOINT, index_name=VS_INDEX)
    desc = idx.describe()
    print(f"  index status: {desc.get('status', {}).get('detailed_state')}")
    print(f"  ready_to_serve: {desc.get('status', {}).get('ready')}")
    return idx


@step("2/4 VS similarity_search HYBRID")
def probe_vs_search(idx):
    res = idx.similarity_search(
        query_text="indemnification clause",
        columns=["chunk_id", "doc_id", "chunk_to_retrieve"],
        num_results=3,
        query_type="HYBRID",
    )
    rows = res.get("result", {}).get("data_array", [])
    assert rows, "no rows returned from VS"
    print(f"  rows returned: {len(rows)}")
    print(f"  top columns: {[c['name'] for c in res['manifest']['columns']]}")
    print(f"  top score: {rows[0][-1]:.4f}")
    print(f"  top snippet: {rows[0][2][:120]}...")
    return rows


@step("3/4 Volume files.download")
def probe_volume():
    from databricks.sdk import WorkspaceClient
    w = WorkspaceClient()
    resp = w.files.download(SAMPLE_VOLUME_PATH)
    data = resp.contents.read()
    assert len(data) > 1024, f"PDF too small: {len(data)} bytes"
    print(f"  PDF bytes: {len(data):,}")
    print(f"  first 4 bytes (PDF magic): {data[:4]}")


@step("4/4 Genie start_conversation_and_wait")
def probe_genie():
    from databricks.sdk import WorkspaceClient
    w = WorkspaceClient()
    msg = w.genie.start_conversation_and_wait(
        space_id=GENIE_SPACE_ID,
        content="How many documents are in the corpus?",
    )
    print(f"  conversation_id: {msg.conversation_id}")
    print(f"  message_id: {msg.id}")
    print(f"  status: {msg.status}")
    if msg.attachments:
        first = msg.attachments[0]
        if first.text:
            print(f"  text answer: {first.text.content[:200]}")
        if first.query:
            print(f"  generated SQL (first 200): {first.query.query[:200]}")
    else:
        print("  WARN: no attachments returned")


def main():
    try:
        idx = probe_vs_index()
        probe_vs_search(idx)
        probe_volume()
        probe_genie()
    except Exception:
        print("\n=== PROBE FAILED ===")
        sys.exit(1)
    print("\n=== ALL FOUR PROBES PASSED ===")


if __name__ == "__main__":
    main()
