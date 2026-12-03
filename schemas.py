from pydantic import BaseModel

class ChatRequest(BaseModel):
    session_id: str = "user_1"
    message: str
    use_rag: bool = False  # 新增：是否开启知识库模式

class ClearRequest(BaseModel):
    session_id: str = "user_1"
