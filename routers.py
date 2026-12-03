import asyncio
from fastapi import APIRouter, UploadFile, File, HTTPException
from fastapi.responses import StreamingResponse
from schemas import ChatRequest, ClearRequest
from services import stream_chat, clear_history
from rag_service import rag_service


router = APIRouter()

@router.post("/chat")
async def chat(req: ChatRequest):
    return StreamingResponse(
        stream_chat(req.session_id, req.message,req.use_rag),
        media_type="text/event-stream"
    )
@router.post("/clear")
async def clear(req: ClearRequest):
        clear_history(req.session_id)
        return {"status": "ok", "message": f"已清空 {req.session_id} 的历史记录"}

@router.post("/rag/upload")
async def upload_rag_file(file: UploadFile = File(...)):
    file_bytes = await file.read()
    try:
        result = await asyncio.to_thread(rag_service.add_file, file.filename, file_bytes)
        return {"status": "ok", **result}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"文档处理失败: {str(e)}")


@router.get("/rag/status")
async def rag_status():
    return rag_service.get_status()


@router.post("/rag/clear")
async def rag_clear():
    rag_service.clear()
    return {"status": "ok", "message": "已清空知识库"}


