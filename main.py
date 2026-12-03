from fastapi import FastAPI
from routers import router
from fastapi.responses import FileResponse

app = FastAPI()
app.include_router(router)

@app.get("/")
async def index():
    return FileResponse("index.html")

