import shutil
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.agent import run_mcp_agent
from app.ingest import get_chroma_collection, ingest_pdf_to_chroma

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
UPLOAD_DIR = BASE_DIR.parent / "uploaded_docs"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="AXEN RAG Agent", version="0.2.0")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, description="User question about uploaded PDFs or tools")
    top_k: int = Field(default=6, ge=1, le=12)


@app.get("/")
def serve_ui() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
def health_check() -> dict[str, Any]:
    collection = get_chroma_collection()
    return {
        "status": "ok",
        "chunks_indexed": collection.count(),
    }


@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...)) -> dict[str, Any]:
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files (.pdf) are supported.")

    safe_name = Path(file.filename).name
    dest_path = UPLOAD_DIR / safe_name

    with dest_path.open("wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    try:
        result = ingest_pdf_to_chroma(dest_path)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to ingest PDF: {exc}") from exc

    if result["chunks_added"] == 0:
        raise HTTPException(
            status_code=400,
            detail="No extractable text found in PDF (scanned/image-only PDFs are not supported).",
        )

    return {
        "message": f"Successfully indexed {safe_name}",
        **result,
    }


@app.post("/ask")
async def ask_question(payload: AskRequest) -> dict[str, Any]:
    try:
        return await run_mcp_agent(question=payload.question, top_k=payload.top_k)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Agent query failed: {exc}") from exc