from retriever import retrieve
from prompt import build_prompt
from llm import generate_answer

def rag_answer(question: str):
    """
    Complete RAG pipeline:
    1. Retrieve relevant chunks
    2. Build prompt
    3. Generate LLM answer
    Returns answer, context chunks, metadata
    """
    chunks, metadata = retrieve(question)
    context = "\n\n".join(chunks)
    prompt = build_prompt(context, question)
    answer = generate_answer(prompt)
    return answer, chunks, metadata
