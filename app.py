import os
import gradio as gr

from src.rag import RAGPipeline, ParquetVectorStore

# Put your prebuilt parquet here:
# data/raw/complaint_embeddings.parquet   (recommended)
PARQUET_PATH = os.getenv("EMBED_PARQUET_PATH", "data/raw/complaint_embeddings.parquet")


def load_pipeline():
    vs = ParquetVectorStore(PARQUET_PATH)
    return RAGPipeline(vs)


PIPE = load_pipeline()


def format_sources(chunks):
    out = []
    for i, c in enumerate(chunks, 1):
        meta = c.metadata or {}
        product = meta.get("product_category", meta.get("product", ""))
        cid = meta.get("complaint_id", "")
        issue = meta.get("issue", "")
        out.append(
            f"Source {i} | product={product} | complaint_id={cid} | issue={issue}\n"
            f"{c.text}"
        )
    return "\n\n---\n\n".join(out) if out else "No sources retrieved."


def chat(question, product_filter, top_k):
    product_filter = (product_filter or "").strip()
    if product_filter == "":
        product_filter = None

    answer, chunks = PIPE.ask(question, top_k=int(top_k), product_filter=product_filter)
    sources = format_sources(chunks)
    return answer, sources


with gr.Blocks(title="CrediTrust Complaint RAG Assistant") as demo:
    gr.Markdown("# CrediTrust Complaint Chatbot (RAG)")
    gr.Markdown("Ask plain-English questions about complaints. Sources are shown for trust and verification.")

    with gr.Row():
        question = gr.Textbox(label="Your Question", placeholder="e.g., Why are people unhappy with Credit Cards?")
    with gr.Row():
        product_filter = gr.Dropdown(
            label="Optional: Filter by Product",
            choices=["", "Credit card", "Personal loan", "Savings account", "Money transfers", "Money transfer"],
            value=""
        )
        top_k = gr.Slider(label="Top-K Sources", minimum=3, maximum=10, value=5, step=1)

    with gr.Row():
        submit = gr.Button("Ask")
        clear = gr.Button("Clear")

    answer = gr.Textbox(label="AI Answer", lines=6)
    sources = gr.Textbox(label="Retrieved Sources", lines=12)

    submit.click(fn=chat, inputs=[question, product_filter, top_k], outputs=[answer, sources])
    clear.click(fn=lambda: ("", "", ""), inputs=[], outputs=[question, answer, sources])

if __name__ == "__main__":
    demo.launch()

