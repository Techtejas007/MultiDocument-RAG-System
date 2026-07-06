# 📄 Multi-Document RAG System using LangChain + Ollama

A Retrieval-Augmented Generation (RAG) application that answers questions from multiple PDF documents using local AI.

## Features

- 📄 Reads multiple PDF files
- ✂️ Intelligent document chunking
- 🔎 Semantic search using Chroma Vector Database
- 🤖 Local LLM with Ollama (Llama 3.2)
- 💻 Runs completely offline
- ⚡ Built with Python and LangChain

## Tech Stack

- Python
- LangChain
- ChromaDB
- Ollama
- Hugging Face Embeddings
- PyPDF

## Installation

```bash
git clone https://github.com/YOUR_USERNAME/MultiDocument_RAG_System.git
cd MultiDocument_RAG_System

pip install -r requirements.txt
```

Install Ollama

```bash
ollama pull llama3.2
```

Run

```bash
python app.py
```

## Project Structure

```
data/
    PDFs

↓

PyPDFLoader

↓

Text Splitter

↓

Embeddings

↓

ChromaDB

↓

Retriever

↓

Llama 3.2

↓

Answer
```

## Future Improvements

- Streamlit UI
- PDF Upload
- Chat History
- Source Citations
- Multiple LLM Support