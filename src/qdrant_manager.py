import json
from pathlib import Path

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct


QDRANT_URL = "http://localhost:6333"
COLLECTION_NAME = "research_papers"
VECTOR_SIZE = 384

CHUNKS_FILE = Path("processed/chunks.json")
EMBEDDINGS_FILE = Path("processed/embeddings.npz")


def get_qdrant_client():
    return QdrantClient(url=QDRANT_URL)


def create_collection(client):
    existing_collections = [
        collection.name
        for collection in client.get_collections().collections
    ]

    if COLLECTION_NAME in existing_collections:
        print(f"Collection '{COLLECTION_NAME}' already exists.")
        return

    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(
            size=VECTOR_SIZE,
            distance=Distance.COSINE
        )
    )

    print(f"Collection '{COLLECTION_NAME}' created successfully.")


def load_data():
    with open(CHUNKS_FILE, "r", encoding="utf-8") as file:
        chunks = json.load(file)

    data = np.load(EMBEDDINGS_FILE)
    embeddings = data["embeddings"]

    return chunks, embeddings


def insert_embeddings(client, chunks, embeddings):
    points = []

    for index, (chunk, embedding) in enumerate(
        zip(chunks, embeddings)
    ):
        points.append(
            PointStruct(
                id=index,
                vector=embedding.tolist(),
                payload={
                    "text": chunk["text"],
                    "paper": chunk["metadata"]["paper"],
                    "page": chunk["metadata"]["page"],
                    "chunk_id": chunk["metadata"]["chunk_id"]
                }
            )
        )

    client.upsert(
        collection_name=COLLECTION_NAME,
        points=points
    )

    print(f"Inserted {len(points)} vectors into Qdrant.")


if __name__ == "__main__":
    client = get_qdrant_client()

    create_collection(client)

    print("Loading chunks and embeddings...")

    chunks, embeddings = load_data()

    print(f"Chunks: {len(chunks)}")
    print(f"Embeddings: {embeddings.shape}")

    insert_embeddings(
        client,
        chunks,
        embeddings
    )