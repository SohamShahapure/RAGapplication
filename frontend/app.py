import streamlit as st
import requests

st.title("Local RAG Assistant")

uploaded_files = st.file_uploader(
    "Upload TXT/PDF files",
    type=["txt", "pdf"],
    accept_multiple_files=True
)

if st.button("Upload Files"):

    if uploaded_files:

        files = []

        for file in uploaded_files:
            files.append(
                (
                    "files",
                    (
                        file.name,
                        file.getvalue()
                    )
                )
            )

        response = requests.post(
            "http://localhost:8000/upload",
            files=files
        )

        st.success(response.json()["message"])

question = st.text_input("Ask a question")

if st.button("Ask"):

    response = requests.post(
        "http://localhost:8000/query",
        json={
            "question": question
        }
    )

    data = response.json()

    st.subheader("Answer")
    st.write(data["answer"])

    st.subheader("Sources")

    for source in data["sources"]:
        st.write(source)
