
import streamlit as st
import pdfplumber
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_groq import ChatGroq



# 🔎 Detect Agent (PDF Only as of now )
# ==========================================================
def detect_agent(uploaded_file):
    if uploaded_file is None:
        raise ValueError("Please upload a PDF file.")

    if not uploaded_file.name.lower().endswith(".pdf"):
        raise ValueError("Only PDF files are supported.")

    return uploaded_file


# Summarizer Agent (Map-Reduce + User Prompt)
# ==========================================================
def summarizer_agent(pdf_file, base_temp, user_prompt):

    # ---- Extract text ----
    text = ""
    with pdfplumber.open(pdf_file) as pdf:
        for page in pdf.pages:
            content = page.extract_text()
            if content:
                text += content

    docs = [Document(page_content=text)]

    # ---- Split into chunks ----
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )
    chunks = splitter.split_documents(docs)


    # MAP STEP
    # =========================
    




    # REDUCE STEP
    # =========================





#  Streamlit App
# ==========================================================
st.title(" Text Summarizer Agent")

uploaded_file = st.file_uploader("Upload a PDF", type="pdf")

#  Temperature slider
base_temp = st.slider(
    "Select Temperature",
    min_value=0.0,
    max_value=1.0,
    value=0.3,
    step=0.05
)

# User-defined summary instruction
user_prompt = st.text_area(
    "How do you envision the summary?",
    height=50
)

st.write(f"You wrote {len(user_prompt)} characters.")

if st.button("Run Agent"):
    try:
        pdf_file = detect_agent(uploaded_file)
        summary = summarizer_agent(pdf_file, base_temp, user_prompt)
        st.success(summary)

    except Exception as e:
        st.error(str(e))
