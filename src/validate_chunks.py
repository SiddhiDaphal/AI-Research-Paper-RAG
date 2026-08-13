import json
from pathlib import Path
from collections import Counter


CHUNKS_FILE = Path("processed/chunks.json")


def load_chunks():
    with open(CHUNKS_FILE, "r", encoding="utf-8") as file:
        return json.load(file)


def validate_chunks(chunks):
    print("=" * 60)
    print("CHUNK VALIDATION REPORT")
    print("=" * 60)

    # 1. Total chunks
    print(f"\nTotal chunks: {len(chunks)}")

    # 2. Empty chunks
    empty_chunks = [
        chunk for chunk in chunks
        if not chunk.get("text", "").strip()
    ]

    print(f"Empty chunks: {len(empty_chunks)}")

    # 3. Chunk IDs
    chunk_ids = [
        chunk["metadata"]["chunk_id"]
        for chunk in chunks
    ]

    duplicate_ids = len(chunk_ids) - len(set(chunk_ids))

    print(f"Duplicate chunk IDs: {duplicate_ids}")

    # 4. Missing metadata
    missing_metadata = []

    for chunk in chunks:
        metadata = chunk.get("metadata", {})

        if not metadata.get("paper"):
            missing_metadata.append(chunk["metadata"].get("chunk_id"))

        elif not metadata.get("page"):
            missing_metadata.append(chunk["metadata"].get("chunk_id"))

    print(f"Chunks with missing metadata: {len(missing_metadata)}")

    # 5. Chunk length statistics
    lengths = [
        len(chunk["text"])
        for chunk in chunks
        if chunk.get("text")
    ]

    print("\nChunk length statistics:")
    print(f"Minimum characters: {min(lengths)}")
    print(f"Maximum characters: {max(lengths)}")
    print(f"Average characters: {sum(lengths) / len(lengths):.2f}")

    # 6. Paper distribution
    paper_counts = Counter(
        chunk["metadata"]["paper"]
        for chunk in chunks
    )

    print("\nChunks per paper:")

    for paper, count in sorted(paper_counts.items()):
        print(f"{paper}: {count}")

    # 7. Overall result
    print("\n" + "=" * 60)

    if (
        len(chunks) > 0
        and len(empty_chunks) == 0
        and duplicate_ids == 0
        and len(missing_metadata) == 0
    ):
        print("VALIDATION PASSED")
    else:
        print("VALIDATION FAILED")

    print("=" * 60)


if __name__ == "__main__":
    chunks = load_chunks()
    validate_chunks(chunks)