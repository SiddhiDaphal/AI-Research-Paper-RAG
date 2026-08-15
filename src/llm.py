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
        ],
        options={
            "temperature": 0,
            "num_ctx": 8192
        }
    )

    return response["message"]["content"]