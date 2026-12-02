from fastapi import APIRouter
from fastapi.responses import StreamingResponse
from schemas import ChatRequest, ClearRequest
from services import stream_chat,clear_history


router = APIRouter()

@router.post("/chat")
async def chat(req: ChatRequest):
    return StreamingResponse(
        stream_chat(req.session_id, req.message),
        media_type="text/event-stream"
    )
@router.post("/clear")
async def clear(req: ClearRequest):
        clear_history(req.session_id)
        return {"status": "ok", "message": f"已清空 {req.session_id} 的历史记录"}


