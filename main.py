import streamlit as st
import pdfplumber
import pandas as pd
import pytesseract
from PIL import Image
from typing import TypedDict, List, Any

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS 
# Replace FAISS with the specific vector store you are using (e.g., Chroma, Pinecone)

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.document_loaders import TextLoader,YoutubeLoader, UnstructuredURLLoader
from langchain_groq import ChatGroq
from langgraph.graph import StateGraph, END

# PDF generation
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.lib.pagesizes import A4


# ==============================
# STREAMLIT UI
# ==============================

st.set_page_config(page_title="Multi-Agent AI text summarizer", layout="wide")
st.title("🧠 Multi-Agent Collaboration AI text summarizer")

groq_api_key = st.text_input("Enter Groq API Key", type="password")


col1, col2 = st.columns(2)

with col1:
    uploaded_file = st.file_uploader(
        "Upload PDF, CSV, JPG, PNG",
        type=["pdf", "csv", "jpg", "jpeg", "png", "webp"]
    )

with col2:
    url_input = st.text_input("Or Enter Website / YouTube URL")

user_prompt = st.text_area("How should the data be summarized?")

run_button = st.button("🚀 Run Multi-Agent System")


# ==============================
# AGENT STATE
# ==============================

class AgentState(TypedDict):
    file: Any
    file_name: str
    url: str
    instruction: str
    source_type: str
    raw_documents: List[Document]
    vector_store: Any
    retrieved_docs: List[Document]
    summary: str
    final_output: str
    logs: List[str]
    error: str  # Non-empty string signals a fatal error; downstream agents skip


def log_step(state, agent_name, message):
    logs = state.get("logs", [])
    logs.append(f"🧠 {agent_name}: {message}")
    return logs


# ==============================
# AGENTS
# ==============================

def supervisor_agent(state: AgentState):
    logs = log_step(state, "Supervisor", "Detecting input type...")
    try:
        file_name = state.get("file_name", "").lower()
        url = state.get("url", "")

        if file_name.endswith((".jpg", ".jpeg", ".png", ".webp")):
            logs.append("Detected: IMAGE")
            return {"source_type": "image", "logs": logs, "error": ""}

        elif file_name.endswith(".pdf"):
            logs.append("Detected: PDF")
            return {"source_type": "pdf", "logs": logs, "error": ""}

        elif file_name.endswith(".csv"):
            logs.append("Detected: CSV")
            return {"source_type": "csv", "logs": logs, "error": ""}

        elif url:
            logs.append("Detected: URL")
            if "youtube.com" in url or "youtu.be" in url:
                return {"source_type": "youtube", "logs": logs, "error": ""}
            return {"source_type": "website", "logs": logs, "error": ""}

        err = "❌ Unsupported or missing input. Upload a file or enter a URL."
        logs.append(err)
        return {"source_type": "unknown", "logs": logs, "error": err}
    except Exception as e:
        err = f"❌ Supervisor error: {e}"
        logs.append(err)
        return {"source_type": "unknown", "logs": logs, "error": err}


def vision_agent(state: AgentState):
    logs = log_step(state, "Vision Agent", "Running OCR extraction...")
    if state.get("error"):
        return {"logs": logs}
    try:
        image = Image.open(state["file"])
        text = pytesseract.image_to_string(image)
        if not text.strip():
            err = "❌ Vision Agent: OCR returned no text. The image may be too blurry or have no readable content."
            logs.append(err)
            return {"raw_documents": [], "logs": logs, "error": err}
        docs = [Document(page_content=text)]
        logs.append(f"Extracted {len(text)} characters from image")
        return {"raw_documents": docs, "logs": logs, "error": ""}
    except Exception as e:
        err = f"❌ Vision Agent error: {e}"
        logs.append(err)
        return {"raw_documents": [], "logs": logs, "error": err}


def data_loader_agent(state: AgentState):
    logs = log_step(state, "Loader Agent", "Loading document content...")
    if state.get("error"):
        return {"logs": logs}
    docs = []
    try:
        if state["source_type"] == "pdf":
            with pdfplumber.open(state["file"]) as pdf:
                for page in pdf.pages:
                    text = page.extract_text()
                    if text:
                        docs.append(Document(page_content=text))

        elif state["source_type"] == "csv":
            df = pd.read_csv(state["file"])
            for row in df.astype(str).values:
                docs.append(Document(page_content=" | ".join(row)))

        elif state["source_type"] == "youtube":
            try:
                loader = YoutubeLoader.from_youtube_url(state["url"])
                docs = loader.load()
                if not docs:
                    raise ValueError("No transcript found. The video may have captions disabled.")
            except Exception as yt_err:
                err = f"❌ YouTube Loader error: {yt_err}"
                logs.append(err)
                return {"raw_documents": [], "logs": logs, "error": err}

        elif state["source_type"] == "website":
            try:
                loader = UnstructuredURLLoader(urls=[state["url"]])
                docs = loader.load()
                if not docs:
                    raise ValueError("No content extracted. The URL may be inaccessible or empty.")
            except Exception as url_err:
                err = f"❌ URL Loader error: {url_err}"
                logs.append(err)
                return {"raw_documents": [], "logs": logs, "error": err}

        if not docs:
            err = "❌ Loader Agent: No content could be extracted from the provided input."
            logs.append(err)
            return {"raw_documents": [], "logs": logs, "error": err}

        logs.append(f"Loaded {len(docs)} document(s)")
        return {"raw_documents": docs, "logs": logs, "error": ""}
    except Exception as e:
        err = f"❌ Loader Agent error: {e}"
        logs.append(err)
        return {"raw_documents": [], "logs": logs, "error": err}


def ingestion_agent(state: AgentState):
    logs = log_step(state, "Ingestion Agent", "Chunking and embedding...")
    if state.get("error"):
        return {"logs": logs}
    try:
        raw_docs = state.get("raw_documents", [])
        if not raw_docs:
            err = "❌ Ingestion Agent: No documents to process."
            logs.append(err)
            return {"vector_store": None, "logs": logs, "error": err}

        splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        split_docs = splitter.split_documents(raw_docs)

        if not split_docs:
            err = "❌ Ingestion Agent: Document splitting produced no chunks."
            logs.append(err)
            return {"vector_store": None, "logs": logs, "error": err}

        embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )
        vector_store = FAISS.from_documents(split_docs, embeddings)
        logs.append(f"Created {len(split_docs)} chunks and indexed into FAISS")
        return {"vector_store": vector_store, "logs": logs, "error": ""}
    except Exception as e:
        err = f"❌ Ingestion Agent error: {e}"
        logs.append(err)
        return {"vector_store": None, "logs": logs, "error": err}


def retriever_agent(state: AgentState):
    logs = log_step(state, "Retriever Agent", "Searching relevant chunks...")
    if state.get("error"):
        return {"logs": logs}
    try:
        vector_store = state.get("vector_store")
        if vector_store is None:
            err = "❌ Retriever Agent: No vector store available."
            logs.append(err)
            return {"retrieved_docs": [], "logs": logs, "error": err}

        instruction = state.get("instruction", "").strip()
        if not instruction:
            err = "❌ Retriever Agent: No summarization instruction provided."
            logs.append(err)
            return {"retrieved_docs": [], "logs": logs, "error": err}

        retrieved = vector_store.similarity_search(instruction, k=5)
        if not retrieved:
            err = "❌ Retriever Agent: No relevant content found for the given instruction."
            logs.append(err)
            return {"retrieved_docs": [], "logs": logs, "error": err}

        logs.append(f"Retrieved {len(retrieved)} relevant chunks")
        return {"retrieved_docs": retrieved, "logs": logs, "error": ""}
    except Exception as e:
        err = f"❌ Retriever Agent error: {e}"
        logs.append(err)
        return {"retrieved_docs": [], "logs": logs, "error": err}


def summarizer_agent(state: AgentState):
    logs = log_step(state, "Summarizer Agent", "Generating draft summary...")
    if state.get("error"):
        return {"logs": logs}
    try:
        retrieved_docs = state.get("retrieved_docs", [])
        if not retrieved_docs:
            err = "❌ Summarizer Agent: No content to summarize."
            logs.append(err)
            return {"summary": "", "logs": logs, "error": err}

        if not groq_api_key:
            err = "❌ Summarizer Agent: Groq API key is missing."
            logs.append(err)
            return {"summary": "", "logs": logs, "error": err}

        llm = ChatGroq(
            model="llama-3.1-8b-instant",
            groq_api_key=groq_api_key
        )
        content = "\n\n".join([doc.page_content for doc in retrieved_docs])
        response = llm.invoke(
            f"""Follow this instruction carefully:
{state['instruction']}

Content:
{content}"""
        )
        logs.append("Draft summary created using user instruction")
        return {"summary": response.content, "logs": logs, "error": ""}
    except Exception as e:
        err = f"❌ Summarizer Agent error: {e}"
        logs.append(err)
        return {"summary": "", "logs": logs, "error": err}


def critic_agent(state: AgentState):
    logs = log_step(state, "Critic Agent", "Improving summary quality...")
    if state.get("error"):
        return {"logs": logs}
    try:
        summary = state.get("summary", "").strip()
        if not summary:
            err = "❌ Critic Agent: No draft summary to improve."
            logs.append(err)
            return {"final_output": "", "logs": logs, "error": err}

        if not groq_api_key:
            err = "❌ Critic Agent: Groq API key is missing."
            logs.append(err)
            return {"final_output": summary, "logs": logs, "error": err}

        llm = ChatGroq(
            model="llama-3.3-70b-versatile",
            groq_api_key=groq_api_key
        )
        improved = llm.invoke(
            f"""Improve clarity, remove redundancy, and polish this summary:

{summary}"""
        )
        logs.append("Final summary improved by Critic")
        return {"final_output": improved.content, "logs": logs, "error": ""}
    except Exception as e:
        err = f"❌ Critic Agent error: {e}"
        logs.append(err)
        # Fall back to the unpolished summary rather than losing all output
        return {"final_output": state.get("summary", ""), "logs": logs, "error": err}


# ==============================
# BUILD GRAPH
# ==============================

def build_graph():
    graph = StateGraph(AgentState)

    graph.add_node("supervisor", supervisor_agent)
    graph.add_node("vision", vision_agent)
    graph.add_node("loader", data_loader_agent)
    graph.add_node("ingestion", ingestion_agent)
    graph.add_node("retriever", retriever_agent)
    graph.add_node("summarizer", summarizer_agent)
    graph.add_node("critic", critic_agent)

    graph.set_entry_point("supervisor")

    def route(state):
        if state["source_type"] == "image":
            return "vision"
        return "loader"

    graph.add_conditional_edges("supervisor", route)
    graph.add_edge("vision", "ingestion")
    graph.add_edge("loader", "ingestion")
    graph.add_edge("ingestion", "retriever")
    graph.add_edge("retriever", "summarizer")
    graph.add_edge("summarizer", "critic")
    graph.add_edge("critic", END)

    return graph.compile()


# ==============================
# RUN SYSTEM
# ==============================

if run_button:

    if not groq_api_key:
        st.error("Enter Groq API Key")
        st.stop()

    if not uploaded_file and not url_input:
        st.error("Upload file or enter URL")
        st.stop()

    app = build_graph()

    with st.spinner("🤖 Agents collaborating..."):
        try:
            result = app.invoke({
                "file": uploaded_file,
                "file_name": uploaded_file.name if uploaded_file else "",
                "url": url_input,
                "instruction": user_prompt,
                "logs": [],
                "error": ""
            })
        except Exception as e:
            st.error(f"❌ Pipeline failed unexpectedly: {e}")
            st.stop()

    # Show error if any agent raised one
    if result.get("error"):
        st.error(result["error"])
        st.subheader("🤖 Agent Collaboration Timeline")
        with st.expander("View Agent Logs"):
            for step in result.get("logs", []):
                st.write(step)
        st.stop()

    st.success("✅ Final Improved Summary")
    st.write(result["final_output"])

    # ==============================
    # PDF DOWNLOAD
    # ==============================

    pdf_path = "AI_Summary.pdf"
    doc = SimpleDocTemplate(pdf_path, pagesize=A4)
    elements = []
    styles = getSampleStyleSheet()
    normal_style = styles["Normal"]

    for line in result["final_output"].split("\n"):
        elements.append(Paragraph(line, normal_style))
        elements.append(Spacer(1, 0.2 * inch))

    doc.build(elements)

    with open(pdf_path, "rb") as f:
        st.download_button(
            "📥 Download Summary as PDF",
            f,
            file_name="AI_Summary.pdf",
            mime="application/pdf"
        )

    st.markdown("---")
    st.subheader("🤖 Agent Collaboration Timeline")
    with st.expander("View Agent Conversation"):
        for step in result["logs"]:
            st.write(step)

    st.markdown("---")
    st.subheader("📊 Agent Flow Diagram")

    st.graphviz_chart("""
        digraph {
            Supervisor -> Vision
            Supervisor -> Loader
            Vision -> Ingestion
            Loader -> Ingestion
            Ingestion -> Retriever
            Retriever -> Summarizer
            Summarizer -> Critic
        }
    """)