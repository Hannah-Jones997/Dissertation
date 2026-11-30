import json
from pathlib import Path
from pymilvus import MilvusClient
from pymilvus import model

COLLECTION_NAME = "peronsal_data"

# Working out file path
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "baseline1" / "data"

client = MilvusClient("personal_data.db")

embedding_fn = model.DefaultEmbeddingFunction()

DATA_FILES = [
    "profile.json",
    "calendar.json",
    "emails.json",
    "documents.json",
    "tasks.json"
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

def load_data():
    records = []

    for filename in DATA_FILES:
        file_path = DATA_DIR / filename

        # Read the JSON files
        data = json.loads(file_path.read_text(encoding="UTF-8"))

        # Convert dictionaries into lists
        if isinstance(data, dict):
            data = [data]

        # Add each individual record
        for record in data:
            records.append({
                "id": record["id"],
                "source": file_path.stem,
                "text": json.dumps(record, ensure_ascii=False)
            })

    return records

def populate_database():
    records = load_data()

    # Extract the text from each record
    texts = [record["text"] for record in records]

    # Generate embeddings
    vectors = embedding_fn.encode_documents(texts)

    # Assign each embedding to its record
    for record, vector in zip(records, vectors):
        record["vector"] = vector.tolist()

    # Insert or update the database
    client.upsert(
        collection_name=COLLECTION_NAME,
        data=records
    )

    print(f"Stored {len(records)} records.")

if __name__ == "__main__":
    create_collection()
    populate_database()
