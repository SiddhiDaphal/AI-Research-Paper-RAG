def format_sources(results):
    sources = []

    for result in results:
        source = (
            f"[{result['source_id']}] "
            f"{result['paper']} - "
            f"Page {result['page']}"
        )

        sources.append(source)

    return "\n".join(sources)

if __name__ == "__main__":
    test_results = [
        {
            "source_id": 1,
            "paper": "paper1.pdf",
            "page": 2
        },
        {
            "source_id": 2,
            "paper": "paper3.pdf",
            "page": 10
        }
    ]

    print(format_sources(test_results))