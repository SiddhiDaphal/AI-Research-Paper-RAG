from pathlib import Path
import pymupdf


DATA_DIR = Path("data/papers")


def load_papers():
    documents = []

    for pdf_path in DATA_DIR.glob("*.pdf"):
        pdf = pymupdf.open(pdf_path)

        for page_number, page in enumerate(pdf, start=1):
            text = page.get_text("text").strip()

            if text:
                documents.append({
                    "paper": pdf_path.name,
                    "page": page_number,
                    "text": text
                })

        pdf.close()

    return documents


if __name__ == "__main__":
    documents = load_papers()

    papers = sorted(
        set(document["paper"] for document in documents)
    )

    print(f"Number of papers: {len(papers)}")
    print(f"Total pages extracted: {len(documents)}")

    print("\nPapers found:")

    for paper in papers:
        print(f"- {paper}")