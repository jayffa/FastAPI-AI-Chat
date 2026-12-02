from pydantic import BaseModel

class ChatRequest(BaseModel):
    session_id: str = "user_1"
    message: str

class ClearRequest(BaseModel):
    session_id: str = "user_1"
