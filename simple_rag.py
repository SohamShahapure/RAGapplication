import os

from langchain_community.document_loaders import TextLoader
from langchain_community.vectorstores import FAISS

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import ChatOllama


llm = ChatOllama(
    model="llama3",
    temperature=0.3
)


text_folder = "rag_files"

all_documents = []

for filename in os.listdir(text_folder):
    if filename.lower().endswith(".txt"):

        file_path = os.path.join(text_folder, filename)

        loader = TextLoader(file_path)

        all_documents.extend(loader.load())

print(f"Loaded {len(all_documents)} documents")


embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


vector_store = FAISS.from_documents(
    all_documents,
    embeddings
)

retriever = vector_store.as_retriever(
    search_kwargs={"k": 3}
)


def main():

    print("Welcome to the Local RAG Assistant")
    print("Type 'exit' to quit.\n")

    while True:

        user_input = input("You: ").strip()

        if user_input.lower() == "exit":
            print("Exiting...")
            break


        relevant_docs = retriever.invoke(user_input)

        retrieved_context = "\n\n".join(
            doc.page_content
            for doc in relevant_docs
        )


        system_prompt = f"""
You are a helpful assistant.

Use ONLY the information provided in the context.

If the answer cannot be found in the context,
say "I don't know based on the provided documents."

Context:

{retrieved_context}
"""

        messages = [
            {
                "role": "system",
                "content": system_prompt
            },
            {
                "role": "user",
                "content": user_input
            }
        ]

        response = llm.invoke(messages)

        print("\nAssistant:")
        print(response.content)
        print()

if __name__ == "__main__":
    main()