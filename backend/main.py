from fastapi import FastAPI, UploadFile, File
from pydantic import BaseModel

from simple_rag import ingest_documents, ask_question
import os

app = FastAPI()

os.makedirs("uploaded_files", exist_ok=True)

VECTOR_STORE = None

class QueryRequest(BaseModel):
    question: str

@app.get("/")
def home():
    return {"status": "running"}

@app.post("/upload")
async def upload_files(files: list[UploadFile] = File(...)):

    saved_files = []

    for file in files:

        path = os.path.join(
            "uploaded_files",
            file.filename
        )

        with open(path, "wb") as f:
            f.write(await file.read())

        saved_files.append(file.filename)

    ingest_documents("uploaded_files")

    return {
        "message": "Files uploaded successfully",
        "files": saved_files
    }

@app.post("/query")
async def query(request: QueryRequest):

    return ask_question(
        request.question
    )