# 📄 AI Text Summarization App

A powerful multi-agent AI document summarization app built with **LangGraph**, **LangChain**, and **Streamlit**. It supports PDFs, CSVs, images (via OCR), and URLs — and generates downloadable PDF summaries.

---

## ✨ Features

- 📁 **Multi-format support**: PDF, CSV, Image (OCR), and URL inputs
- 🤖 **Multi-agent pipeline**: Uses LangGraph agents to extract, summarize, and refine content
- 📊 **Timeline & flow diagram**: Visual representation of the agent collaboration
- 📥 **PDF export**: Download the final summary as a PDF
- 🔗 **Powered by**: OpenAI, Groq, HuggingFace, and Google Generative AI

---

## 🚀 Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/Choezin/text-summarization-ai.git
cd text-summarization-ai
```

### 2. Create a virtual environment

```bash
python -m venv myenv
source myenv/bin/activate  # On Windows: myenv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Set up environment variables

```bash
cp .env.example .env
```

Then edit `.env` and fill in your API keys:

| Variable | Where to get it |
|---|---|
| `OPENAI_API_KEY` | [platform.openai.com](https://platform.openai.com) |
| `LANGCHAIN_API_KEY` | [smith.langchain.com](https://smith.langchain.com) |
| `HF_API_KEY` | [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens) |
| `GROQ_API_KEY` | [console.groq.com](https://console.groq.com) |

### 5. Run the app

```bash
streamlit run main.py
```

Open your browser at `http://localhost:8501`

---

## 📁 Project Structure

```
Text-Summarization/
├── main.py               # Main Streamlit app with multi-agent pipeline
├── requirements.txt      # Python dependencies
├── .env.example          # Template for environment variables
├── .gitignore            # Git ignore rules
└── README.md             # This file
```

---

## 🔒 Security Note

Never commit your `.env` file. It is already listed in `.gitignore`. Always use `.env.example` as a reference template.

---

## 🛠️ Tech Stack

- [Streamlit](https://streamlit.io/) — UI framework
- [LangChain](https://www.langchain.com/) — LLM orchestration
- [LangGraph](https://langchain-ai.github.io/langgraph/) — Multi-agent workflows
- [Groq](https://groq.com/) — Fast LLM inference
- [OpenAI](https://openai.com/) — GPT models
- [HuggingFace](https://huggingface.co/) — Embeddings
- [ReportLab](https://www.reportlab.com/) — PDF generation
- [Pytesseract](https://github.com/madmaze/pytesseract) — OCR for images
