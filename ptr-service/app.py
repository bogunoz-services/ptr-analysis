from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from api.cors import allowed_origins
from api.v1.ptr import router as ptr_router

app = FastAPI(
    title="ptr-service",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins(),
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(ptr_router)


# Bez autoryzacji: aplikacja desktopowa sprawdza tym, czy serwis już wystartował
@app.get("/health")
async def health():
    return {"status": "ok"}
