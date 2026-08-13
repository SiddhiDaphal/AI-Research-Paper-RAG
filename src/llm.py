import ollama


MODEL_NAME = "qwen3:8b"


def generate_response(prompt):
    response = ollama.chat(
        model=MODEL_NAME,
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    return response["message"]["content"]


if __name__ == "__main__":
    prompt = "Explain Retrieval-Augmented Generation in two sentences."

    print("Sending prompt to Qwen3...")

    response = generate_response(prompt)

    print("\nResponse:")
    print(response)