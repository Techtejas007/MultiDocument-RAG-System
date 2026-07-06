import os
from langchain_classic.document_loaders import PyPDFLoader

def load_documents(folder_path: str):
    if not os.path.exists(folder_path):
        raise FileNotFoundError(f"Folder '{folder_path}' does not exist")

    documents = []
    for filename in os.listdir(folder_path):
        if filename.endswith(".pdf"):
            file_path = os.path.join(folder_path, filename)
            print(f"📄 Loading: {filename}")
            try:
                loader = PyPDFLoader(file_path)
                documents.extend(loader.load())
            except Exception as e:
                print(f"❌ Error loading {filename}: {e}")
    return documents



from langchain_classic.text_splitter import RecursiveCharacterTextSplitter


def split_text(documents):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
    )
    chunks = splitter.split_documents(documents)
    print(f"✂️ Created {len(chunks)} chunks")
    return chunks


from langchain_classic.embeddings import HuggingFaceEmbeddings

embedding_function = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


from langchain_classic.vectorstores import Chroma


def create_vector_store(chunks):
    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embedding_function,
        persist_directory="./chroma_db",
        collection_name="rag_docs",
    )
    return vector_store


try:
    from langchain_ollama import ChatOllama
except Exception:
    ChatOllama = None


def format_docs(docs):
    return "\n\n".join(getattr(doc, "page_content", str(doc)) for doc in docs)


def query_rag_system(query_text, vector_store):
    """Retrieve top docs and (optionally) call Ollama if available.

    This keeps the retrieval step simple and avoids hard dependency
    on langchain-core runnable plumbing.
    """
    retriever = vector_store.as_retriever(search_kwargs={"k": 3})
    # prefer the standard method name used by LangChain retrievers
    try:
        docs = retriever.invoke(query_text)
    except Exception:
        # fallback to plain retrieve API
        docs = retriever.retrieve(query_text)

    context = format_docs(docs)

    prompt_text = (
        "You are a helpful assistant.\n"
        "Answer ONLY using the context below. If the answer is not present, say \"I don't know.\"\n\n"
        f"Context:\n{context}\n\nQuestion:\n{query_text}\n"
    )

    if ChatOllama is None:
        return "LLM not available. Retrieved context:\n\n" + context

    llm = ChatOllama(model="llama3")  # requires Ollama running
    try:
        # many langchain model wrappers implement __call__
        return llm(prompt_text)
    except Exception:
        try:
            return str(llm.generate([prompt_text]))
        except Exception as e:
            return f"LLM call failed: {e}\n\nContext:\n{context}"



def main():
    folder_path = "C:\\Users\\tejas\\Downloads\\AI_Projects\\MultiDocument_RAG_System\\data" # CHANGE THIS to your folder path

    if not os.path.exists("./chroma_db"):
        print("📦 No vector DB found. Creating one...")
        docs = load_documents(folder_path)
        chunks = split_text(docs)
        vector_store = create_vector_store(chunks)
        print("Vector database created")
    else:
        print("📦 Loading existing vector DB...")
        vector_store = Chroma(
            persist_directory="./chroma_db",
            embedding_function=embedding_function,
            collection_name="rag_docs"
        )

    while True:
        query = input("\n❓ Ask a question (or type 'exit'): ")
        if query.lower() == "exit":
            break

        print("🤔 Thinking...")
        answer = query_rag_system(query, vector_store)
        print("\n🧠 Answer:\n", answer)

if __name__ == "__main__":
    main()