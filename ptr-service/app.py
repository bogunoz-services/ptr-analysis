from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from api.v1.ptr import router as ptr_router

app = FastAPI(
    title="ptr-service",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(ptr_router)
