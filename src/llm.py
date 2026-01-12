from transformers import pipeline

# Load LLM (example: Mistral-7B-Instruct, replace with available local or HF model)
llm = pipeline(
    "text-generation",
    model="mistralai/Mistral-7B-Instruct-v0.1",
    max_new_tokens=300
)

def generate_answer(prompt: str) -> str:
    """
    Generate answer from LLM using the prompt.
    """
    response = llm(prompt)[0]["generated_text"]
    return response
