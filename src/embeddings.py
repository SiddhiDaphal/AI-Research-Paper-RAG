import json
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer


MODEL_NAME = "BAAI/bge-small-en-v1.5"

CHUNKS_FILE = Path("processed/chunks.json")
OUTPUT_FILE = Path("processed/embeddings.npz")


def load_embedding_model():
    return SentenceTransformer(MODEL_NAME)


def load_chunks():
    with open(CHUNKS_FILE, "r", encoding="utf-8") as file:
        return json.load(file)


def generate_embeddings(model, chunks):
    texts = [chunk["text"] for chunk in chunks]

    embeddings = model.encode(
        texts,
        batch_size=32,
        show_progress_bar=True,
        normalize_embeddings=True
    )

    return np.asarray(embeddings)


if __name__ == "__main__":
    print(f"Loading embedding model: {MODEL_NAME}")

    model = load_embedding_model()

    print("Loading chunks...")
    chunks = load_chunks()

    print(f"Total chunks: {len(chunks)}")

    print("\nGenerating embeddings...")

    embeddings = generate_embeddings(model, chunks)

    print("\nEmbedding generation complete.")

    print(f"Embedding shape: {embeddings.shape}")

    OUTPUT_FILE.parent.mkdir(exist_ok=True)

    np.savez_compressed(
        OUTPUT_FILE,
        embeddings=embeddings
    )

    print(f"Embeddings saved to: {OUTPUT_FILE}")