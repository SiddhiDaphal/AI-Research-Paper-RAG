import json
from pathlib import Path

import numpy as np


EMBEDDINGS_FILE = Path("processed/embeddings.npz")
CHUNKS_FILE = Path("processed/chunks.json")


def validate_embeddings():
    # Load embeddings
    data = np.load(EMBEDDINGS_FILE)
    embeddings = data["embeddings"]

    # Load chunks
    with open(CHUNKS_FILE, "r", encoding="utf-8") as file:
        chunks = json.load(file)

    print("=" * 60)
    print("EMBEDDING VALIDATION REPORT")
    print("=" * 60)

    # Shape
    print(f"\nEmbedding shape: {embeddings.shape}")
    print(f"Number of chunks: {len(chunks)}")

    # Check number of vectors
    vector_count_match = len(embeddings) == len(chunks)

    print(f"Vector count matches chunks: {vector_count_match}")

    # NaN check
    nan_count = np.isnan(embeddings).sum()

    print(f"NaN values: {nan_count}")

    # Infinite values
    inf_count = np.isinf(embeddings).sum()

    print(f"Infinite values: {inf_count}")

    # Norms
    norms = np.linalg.norm(embeddings, axis=1)

    print("\nVector norm statistics:")
    print(f"Minimum norm: {norms.min():.6f}")
    print(f"Maximum norm: {norms.max():.6f}")
    print(f"Average norm: {norms.mean():.6f}")

    # Check normalization
    normalized = np.allclose(norms, 1.0, atol=1e-5)

    print(f"Vectors normalized: {normalized}")

    # Final validation
    print("\n" + "=" * 60)

    if (
        embeddings.shape == (len(chunks), 384)
        and vector_count_match
        and nan_count == 0
        and inf_count == 0
        and normalized
    ):
        print("EMBEDDING VALIDATION PASSED")
    else:
        print("EMBEDDING VALIDATION FAILED")

    print("=" * 60)


if __name__ == "__main__":
    validate_embeddings()