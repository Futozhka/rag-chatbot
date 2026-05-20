from fastapi import FastAPI, UploadFile, File
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
from rag import process_pdf, ask_question

app = FastAPI(title="RAG Chatbot")

app.mount("/static", StaticFiles(directory="static"), name="static")

class QuestionRequest(BaseModel):
    question: str

@app.get("/")
async def root():
    return FileResponse("static/index.html")

@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):
    if not file.filename.endswith(".pdf"):
        return {"error": "Только PDF файлы"}

    contents = await file.read()
    chunks_count = process_pdf(contents, file.filename)

    return {
        "message": f"Документ загружен успешно",
        "filename": file.filename,
        "chunks": chunks_count
    }

@app.post("/ask")
async def ask(request: QuestionRequest):
    result = ask_question(request.question)
    return result