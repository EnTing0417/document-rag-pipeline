import gradio as gr
from langchain.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
from langchain_community.chat_models import ChatOpenAI
from langchain.prompts import PromptTemplate
from langchain_core.messages import HumanMessage
import faiss
import numpy as np

# Load models
embed_model = SentenceTransformer("BAAI/bge-large-en")
llm = ChatOpenAI(openai_api_key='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', model_name="o3", temperature=0.7)

# Globals
texts = []
index = None

def process_pdf(file):
    global texts, index
    loader = PyPDFLoader(file.name)
    pages = loader.load()
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = splitter.split_documents(pages)
    texts = [chunk.page_content for chunk in chunks]
    embeddings = embed_model.encode(texts, normalize_embeddings=True)
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(np.array(embeddings))
    return f"PDF processed with {len(texts)} chunks."

def answer_question(query):
    if not index:
        return "Please upload and process a PDF first."

    try:
        query_embedding = embed_model.encode([query], normalize_embeddings=True)
        D, I = index.search(np.array(query_embedding), 5)
        context = "\n\n".join([texts[i] for i in I[0]])
        prompt = PromptTemplate.from_template(
            "Use the context below to answer the question:\n\n{context}\n\nQuestion: {query}"
        )
        response = llm(
            [HumanMessage(content=prompt.format(context=context, query=query))],
            max_tokens=300  # Limit response length
        )
        return response.content if hasattr(response, "content") else str(response)

    except Exception as e:
        return f"❌ Error: {str(e)}"

# Gradio UI
with gr.Blocks() as demo:
    gr.Markdown("# 📄 PDF RAG Assistant with BGE")
    with gr.Row():
        pdf_input = gr.File(label="Upload PDF")
        process_btn = gr.Button("Process PDF")
    status = gr.Textbox(label="Status")
    with gr.Row():
        query_input = gr.Textbox(label="Ask a question")
        answer_btn = gr.Button("Get Answer")
    answer_output = gr.Textbox(label="Answer")

    process_btn.click(process_pdf, inputs=pdf_input, outputs=status)
    answer_btn.click(answer_question, inputs=query_input, outputs=answer_output)

demo.launch()