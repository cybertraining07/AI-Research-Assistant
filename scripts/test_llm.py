
from app.llm.ollama_client import generate_response


def main():
    prompt = (
        "You are an AI research assistant. "
        "Explain what Retrieval-Augmented Generation "
        "is and give one practical example."
    )

    print("Sending prompt to Ollama...\n")

    answer = generate_response(prompt)

    print("AI RESPONSE:")
    print("-" * 50)
    print(answer)
    print("-" * 50)


if __name__ == "__main__":
    main()
