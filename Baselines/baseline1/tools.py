import json
import time
from pathlib import Path
from pymilvus import MilvusClient, model
from langchain_core.tools import tool

BASE_DIR = Path(__file__).resolve().parent

client = MilvusClient(
    str(BASE_DIR.parent / "personal_data.db")
)

COLLECTION_NAME = "peronsal_data"

embedding_fn = model.DefaultEmbeddingFunction()


@tool
def retrieve_personal_data(query: str) -> tuple[str, dict]:
    """
    Retrieve personal information from the user's emails,
    calendar, documents, tasks and profile.

    Args:
        query: The information to search for.
    """

    start_time = time.perf_counter()

    # Generate query embedding
    query_vector = embedding_fn.encode_queries([query])

    # Search Milvus
    results = client.search(
        collection_name=COLLECTION_NAME,
        data=[query_vector[0].tolist()],
        limit=5,
        output_fields=["source", "text"]
    )

    records = results[0]

    retrieval_time = time.perf_counter() - start_time

    # Collect retrieval statistics
    statistics = {
        "query": query,
        "retrieval_time": retrieval_time,
        "record_ids": [record["id"] for record in records],
        "record_count": len(records),
        "similarity_scores": [
            record["distance"] for record in records
        ]
    }

    return json.dumps(records, ensure_ascii=False), statistics