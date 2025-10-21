from fastapi import FastAPI
from src.routes.rest import rest
from src.routes.ws import socket
app = FastAPI()
from fastapi.middleware.cors import CORSMiddleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router=rest)
app.include_router(router=socket)
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app=app, port=8000 ,host="0.0.0.0")