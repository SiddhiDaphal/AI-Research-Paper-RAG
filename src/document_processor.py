import re
from src.pdf_loader import load_papers


def clean_text(text):
    # Replace multiple spaces/tabs with a single space
    text = re.sub(r"[ \t]+", " ", text)

    # Reduce multiple blank lines to a single blank line
    text = re.sub(r"\n\s*\n+", "\n\n", text)

    # Remove leading/trailing whitespace
    text = text.strip()

    return text


def create_documents():
    pages = load_papers()

    documents = []

    for page in pages:
        cleaned_text = clean_text(page["text"])

        if cleaned_text:
            document = {
                "text": cleaned_text,
                "metadata": {
                    "paper": page["paper"],
                    "page": page["page"]
                }
            }

            documents.append(document)

    return documents


if __name__ == "__main__":
    documents = create_documents()

    print(f"Total documents: {len(documents)}")

    print("\nFirst document:")
    print("=" * 80)

    print("Paper:", documents[0]["metadata"]["paper"])
    print("Page:", documents[0]["metadata"]["page"])

    print("\nCleaned text:")
    print("=" * 80)
    print(documents[0]["text"][:1000])