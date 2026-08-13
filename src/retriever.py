from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer


QDRANT_URL = "http://localhost:6333"
COLLECTION_NAME = "research_papers"
MODEL_NAME = "BAAI/bge-small-en-v1.5"

TOP_K = 5


def load_embedding_model():
    return SentenceTransformer(MODEL_NAME)


def get_qdrant_client():
    return QdrantClient(url=QDRANT_URL)


def search(query, model, client, top_k=TOP_K):
    query_embedding = model.encode(
        query,
        normalize_embeddings=True
    )

    results = client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_embedding.tolist(),
        limit=top_k,
        with_payload=True
    )

    return results.points


def format_results(results):
    formatted_results = []

    for rank, result in enumerate(results, start=1):
        payload = result.payload

        formatted_results.append({
            "rank": rank,
            "score": result.score,
            "text": payload["text"],
            "paper": payload["paper"],
            "page": payload["page"],
            "chunk_id": payload["chunk_id"]
        })

    return formatted_results


if __name__ == "__main__":
    model = load_embedding_model()
    client = get_qdrant_client()

    query = input("\nEnter your research question: ")

    results = search(
        query,
        model,
        client
    )

    formatted_results = format_results(results)

    print("\n" + "=" * 80)
    print("RETRIEVAL RESULTS")
    print("=" * 80)

    for result in formatted_results:
        print(f"\nRank: {result['rank']}")
        print(f"Score: {result['score']:.4f}")
        print(f"Paper: {result['paper']}")
        print(f"Page: {result['page']}")
        print(f"Chunk: {result['chunk_id']}")

        print("\nText:")
        print(result["text"][:1000])

        print("-" * 80)