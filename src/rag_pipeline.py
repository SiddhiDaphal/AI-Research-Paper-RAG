from src.retriever import (
    load_embedding_model,
    get_qdrant_client,
    search,
    format_results
)

from src.llm import generate_response


TOP_K = 5


def build_context(results):
    context_parts = []

    for result in results:
        context_parts.append(
            f"""
Paper: {result['paper']}
Page: {result['page']}
Chunk ID: {result['chunk_id']}

Content:
{result['text']}
"""
        )

    return "\n".join(context_parts)


def create_prompt(question, context):
    prompt = f"""
You are an AI research paper assistant.

Answer the user's question using ONLY the research paper
context provided below.

If the answer cannot be found in the provided context,
say:

"I could not find enough information in the provided
research papers."

Do not use outside knowledge.
Do not invent facts.
Do not make unsupported claims.

Always mention the paper name and page number when
using information from the context.

Research Paper Context:
=======================

{context}

=======================

User Question:
{question}

Answer:
"""

    return prompt


def run_rag(question):
    print("\nLoading embedding model...")

    model = load_embedding_model()

    client = get_qdrant_client()

    print("Retrieving relevant research paper chunks...")

    results = search(
        question,
        model,
        client,
        top_k=TOP_K
    )

    formatted_results = format_results(results)

    context = build_context(formatted_results)

    prompt = create_prompt(
        question,
        context
    )

    print("Generating answer with Qwen3...\n")

    answer = generate_response(prompt)

    return answer, formatted_results


if __name__ == "__main__":

    question = input(
        "\nEnter your research question: "
    )

    answer, sources = run_rag(question)

    print("\n")
    print("=" * 80)
    print("RAG ANSWER")
    print("=" * 80)

    print(answer)

    print("\n")
    print("=" * 80)
    print("SOURCES")
    print("=" * 80)

    for source in sources:

        print(
            f"\n[{source['rank']}] "
            f"{source['paper']} "
            f"- Page {source['page']}"
        )

        print(
            f"Score: {source['score']:.4f}"
        )