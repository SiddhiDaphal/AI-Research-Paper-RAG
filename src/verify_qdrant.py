from qdrant_client import QdrantClient


QDRANT_URL = "http://localhost:6333"
COLLECTION_NAME = "research_papers"


def verify_collection():
    client = QdrantClient(url=QDRANT_URL)

    collection_info = client.get_collection(
        collection_name=COLLECTION_NAME
    )

    print("=" * 60)
    print("QDRANT COLLECTION VALIDATION")
    print("=" * 60)

    print(f"\nCollection: {COLLECTION_NAME}")

    print(f"Vector count: {collection_info.points_count}")

    print(f"Vector size: {collection_info.config.params.vectors.size}")

    print(
        f"Distance: "
        f"{collection_info.config.params.vectors.distance}"
    )

    print("\n" + "=" * 60)

    if (
        collection_info.points_count == 526
        and collection_info.config.params.vectors.size == 384
    ):
        print("QDRANT VALIDATION PASSED")
    else:
        print("QDRANT VALIDATION FAILED")

    print("=" * 60)


if __name__ == "__main__":
    verify_collection()