import os

from langchain_community.document_loaders import (
    TextLoader,
    PyPDFLoader
)

from langchain_text_splitters import (
    RecursiveCharacterTextSplitter
)

from langchain_community.vectorstores import FAISS

from langchain_huggingface import HuggingFaceEmbeddings

from langchain_ollama import ChatOllama



VECTOR_STORE = None

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

llm = ChatOllama(
    model="llama3",
    temperature=0.3
)


def ingest_documents(folder_path: str):

    global VECTOR_STORE

    documents = []

    print("\n[INFO] Loading documents...")

    for filename in os.listdir(folder_path):

        file_path = os.path.join(
            folder_path,
            filename
        )

        if filename.lower().endswith(".txt"):

            print(
                f"[INFO] Loading TXT: {filename}"
            )

            loader = TextLoader(file_path)

            documents.extend(
                loader.load()
            )

       

        elif filename.lower().endswith(".pdf"):

            print(
                f"[INFO] Loading PDF: {filename}"
            )

            loader = PyPDFLoader(file_path)

            documents.extend(
                loader.load()
            )

    if len(documents) == 0:

        print(
            "[WARNING] No documents found."
        )

        return

    print(
        f"[INFO] Loaded {len(documents)} documents/pages"
    )



    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100
    )

    chunks = splitter.split_documents(
        documents
    )

    print(
        f"[INFO] Created {len(chunks)} chunks"
    )



    print(
        "[INFO] Building FAISS index..."
    )

    VECTOR_STORE = FAISS.from_documents(
        chunks,
        embeddings
    )

    print(
        f"[INFO] Indexed {len(chunks)} chunks"
    )




def ask_question(question: str):

    global VECTOR_STORE

    if VECTOR_STORE is None:

        return {
            "answer":
                "No documents uploaded yet.",
            "sources": []
        }


    retriever = VECTOR_STORE.as_retriever(
        search_kwargs={"k": 3}
    )

    docs = retriever.invoke(question)

    print(
        f"[INFO] Retrieved {len(docs)} chunks"
    )



    context = "\n\n".join(
        doc.page_content
        for doc in docs
    )

   
    prompt = f"""
You are a helpful assistant.

Answer ONLY from the provided context.

If the answer cannot be found in the context,
respond with:

"I don't know based on the uploaded documents."

Context:

{context}

Question:
{question}
"""

   

    response = llm.invoke(prompt)



    sources = []

    for doc in docs:

        source = doc.metadata.get(
            "source",
            "Unknown"
        )

        page = doc.metadata.get("page")

        if page is not None:

            sources.append(
                f"{os.path.basename(source)} "
                f"(Page {page + 1})"
            )

        else:

            sources.append(
                os.path.basename(source)
            )

    return {
        "answer": response.content,
        "sources": list(set(sources))
    }