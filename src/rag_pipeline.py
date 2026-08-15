from src.retriever import (
    load_embedding_model,
    get_qdrant_client,
    search,
    multi_query_search,
    format_results
)

from src.llm import generate_response
from src.citation_validator import validate_citations

TOP_K = 5
SIMILARITY_THRESHOLD = 0.60

def build_context(results):
    context_parts = []

    for result in results:
        context_parts.append(
            f"""
SOURCE [{result['source_id']}]
PAPER: {result['paper']}
PAGE: {result['page']}

EVIDENCE:
{result['text']}

END SOURCE [{result['source_id']}]
"""
        )

    return "\n".join(context_parts)


def create_prompt(question, context):

    prompt = f"""
/no_think

You are a research paper question-answering assistant.

Answer the question using ONLY the evidence below.

IMPORTANT:
- Read ALL sources before answering.
- The sources contain information about BOTH RETRO and LLaMA.
- Source [1], [2], and [3] discuss RETRO.
- Source [4], [5], and [6] discuss LLaMA.
- Do NOT claim RETRO is missing.
- Do NOT use outside knowledge.
- Do NOT invent information.
- Every factual claim must include a citation such as [1], [4].
- Compare the two models directly.
- Keep the answer concise.
- Do not create a separate Sources section.

QUESTION:
{question}

EVIDENCE:

{context}

Now answer the question.

Your answer MUST:
1. Explain RETRO's approach using [1], [2], or [3].
2. Explain LLaMA's approach using [4], [5], or [6].
3. Compare their approaches.
4. Include citations immediately after factual claims.

ANSWER:
"""

    return prompt

def is_comparison_question(question):
    comparison_keywords = [
        "compare",
        "comparison",
        "difference",
        "differences",
        "versus",
        "vs",
        "contrast"
    ]

    question_lower = question.lower()

    return any(
        keyword in question_lower
        for keyword in comparison_keywords
    )

def create_comparison_queries(question):
    """
    Create focused retrieval queries for comparison questions.
    """

    question_lower = question.lower()

    queries = []

    if "retro" in question_lower:
        queries.append(
            "What is RETRO and how does retrieval improve language model performance?"
        )

    if "llama" in question_lower:
        queries.append(
            "What is LLaMA and how was it trained?"
        )

    return queries

def run_rag(question):
    print("\nLoading embedding model...")

    model = load_embedding_model()

    client = get_qdrant_client()

    print("Retrieving relevant research paper chunks...")

    if is_comparison_question(question):
        print("Comparison question detected.")
        print("Performing multi-query retrieval...")

        comparison_queries = create_comparison_queries(question)

        if comparison_queries:

            results = multi_query_search(
                comparison_queries,
                model,
                client,
                top_k_per_query=3
                )
        else:
            results = search(
                question,
                model,
                client,
                top_k=TOP_K
            )
    else:
        results = search(
            question,
            model,
            client,
            top_k=TOP_K
        )

    formatted_results = format_results(results)

    filtered_results = [
        result
        for result in formatted_results
        if result["score"] >= SIMILARITY_THRESHOLD
        ]

    if not filtered_results:
        return (
            "I could not find sufficient information in the "
            "provided research papers.",
            [],
            {
                "valid": [],
                "invalid": []
                }
                )

    context = build_context(filtered_results)

    prompt = create_prompt(
        question,
        context
    )

    print("\n" + "=" * 80)
    print("DEBUG: PROMPT SENT TO QWEN3")
    print("=" * 80)
    print(prompt)
    print("=" * 80)

    print("Generating answer with Qwen3...\n")

    answer = generate_response(prompt)
    
    citation_result = validate_citations(
        answer,
        filtered_results
    )

    return answer, filtered_results, citation_result

if __name__ == "__main__":

    question = input(
        "\nEnter your research question: "
    )

    answer, sources, citation_result = run_rag(question)

    print("\n")
    print("=" * 80)
    print("RAG ANSWER")
    print("=" * 80)

    print(answer)

    print("\n")
    print("=" * 80)
    print("CITATION VALIDATION")
    print("=" * 80)

    print(
        f"Valid citations: "
        f"{citation_result['valid']}"
    )

    print(
        f"Invalid citations: "
        f"{citation_result['invalid']}"
    )

    print("\n")     
    print("=" * 80)
    print("SOURCE REFERENCES")
    print("=" * 80)

    for source in sources:
        print(
            f"\n[{source['source_id']}] "
            f"{source['paper']} "
            f"- Page {source['page']}"
        )
        print(
            f"Score: {source['score']:.4f}"
            )