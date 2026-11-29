import json
import ollama
from pathlib import Path
from pymilvus import MilvusClient
from pymilvus import model

client = MilvusClient("personal_data.db")
COLLECTION_NAME = "peronsla_data"

embedding_fn = model.DefaultEmbeddingFunction()

DATA_FILES = [
    "profile.json",
    "calendar.json",
    "emails.json",
    "documents.json",
    "tasks.json",
]

# Create collection (basically the database table)
def create_collection():
    if not client.has_collection(COLLECTION_NAME):
        client.create_collection(
            collection_name=COLLECTION_NAME,
            dimension=embedding_fn.dim,
            metric_type="COSINE",
            auto_id=False,
            id_type="string",
            max_length=64,
            enable_dynamic_field=True
        )

        print("Collection created.")
