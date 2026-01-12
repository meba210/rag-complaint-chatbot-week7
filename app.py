import gradio as gr
from src.rag_pipeline import rag_answer

def chat(question):
    answer, chunks, metadata = rag_answer(question)

    sources = ""
    for i, meta in enumerate(metadata):
        sources += f"\nSource {i+1} | Product: {meta.get('product')} | Company: {meta.get('company')}"

    return answer, sources

with gr.Blocks(title="RAG Complaint Chatbot") as demo:
    gr.Markdown("# 🧾 Complaint Analysis Chatbot (RAG)")
    gr.Markdown(
        "Ask questions about customer complaints. "
        "Answers are generated using retrieved complaint data."
    )

    question_input = gr.Textbox(
        label="Enter your question",
        placeholder="Why are customers unhappy with credit cards?"
    )

    answer_output = gr.Textbox(label="Answer")
    source_output = gr.Textbox(label="Sources")

    submit_btn = gr.Button("Ask")

    submit_btn.click(
        fn=chat,
        inputs=question_input,
        outputs=[answer_output, source_output]
    )

demo.launch()
