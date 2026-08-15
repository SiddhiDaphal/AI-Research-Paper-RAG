import re


def extract_citation_ids(answer):
    """
    Extract citation IDs such as [1], [2], [3]
    from the generated answer.
    """

    citations = re.findall(r"\[(\d+)\]", answer)

    return [int(citation) for citation in citations]


def validate_citations(answer, sources):
    """
    Validate citations in the generated answer
    against the retrieved sources.
    """

    cited_ids = extract_citation_ids(answer)

    valid_ids = {
        source["source_id"]
        for source in sources
    }

    valid_citations = []
    invalid_citations = []

    for citation_id in cited_ids:

        if citation_id in valid_ids:

            if citation_id not in valid_citations:
                valid_citations.append(citation_id)

        else:

            if citation_id not in invalid_citations:
                invalid_citations.append(citation_id)

    return {
        "valid": valid_citations,
        "invalid": invalid_citations
    }


if __name__ == "__main__":

    test_answer = (
        "LoRA uses low-rank matrices [1] "
        "while keeping pretrained weights frozen [2]. "
        "This reduces parameters [7]."
    )

    test_sources = [
        {"source_id": 1},
        {"source_id": 2},
        {"source_id": 3},
        {"source_id": 4},
        {"source_id": 5}
    ]

    result = validate_citations(
        test_answer,
        test_sources
    )

    print("Citation validation result:")
    print(result)