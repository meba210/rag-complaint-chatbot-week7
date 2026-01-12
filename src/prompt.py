def build_prompt(context: str, question: str) -> str:
    """
    Builds a prompt for the LLM using the retrieved context.
    """
    return f"""
You are a financial analyst assistant for CrediTrust.

Use ONLY the complaint excerpts below to answer the question.
If the answer is not in the context, say you don't have enough information.

Context:
{context}

Question:
{question}

Answer:
"""
