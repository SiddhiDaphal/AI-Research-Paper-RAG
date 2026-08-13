import json
from pathlib import Path
from langchain_text_splitters import RecursiveCharacterTextSplitter
from src.document_processor import create_documents


CHUNK_SIZE = 3500
CHUNK_OVERLAP = 500


def create_chunks():
    documents = create_documents()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=len,
        separators=[
            "\n\n",
            "\n",
            ". ",
            " ",
            ""
        ]
    )

    chunks = []
    global_chunk_id = 0

    for document in documents:
        split_texts = splitter.split_text(document["text"])

        for text in split_texts:
            chunks.append({
                "text": text,
                "metadata": {
                    "paper": document["metadata"]["paper"],
                    "page": document["metadata"]["page"],
                    "chunk_id": f"chunk_{global_chunk_id:06d}"
                }
            })

            global_chunk_id += 1

    return chunks


if __name__ == "__main__":
    chunks = create_chunks()

    print(f"Total chunks: {len(chunks)}")

    output_dir = Path("processed")
    output_dir.mkdir(exist_ok=True)

    output_file = output_dir / "chunks.json"

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False, indent=2)

    print(f"Chunks saved to: {output_file}")

    print("\nFirst 3 chunks:")
    print("=" * 80)

    for chunk in chunks[:3]:
        print(f"\nPaper: {chunk['metadata']['paper']}")
        print(f"Page: {chunk['metadata']['page']}")
        print(f"Chunk ID: {chunk['metadata']['chunk_id']}")
        print(f"Characters: {len(chunk['text'])}")

        print("\nText:")
        print(chunk["text"][:500])

        print("-" * 80)