from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from api.exceptions.fitting_exceptions import FittingError, FittingNotFoundError
from api.v1.fittings import router as fittings_router
from infrastructure.database.init import init_database


@asynccontextmanager
async def lifespan(app: FastAPI):
    print("APP: starting database initialization", flush=True)

    init_database()

    print("APP: database initialization completed", flush=True)
    yield


app = FastAPI(
    title="ptr-platform-service",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(fittings_router)


# Brak wyniku o danym hashu -> 404, pozostałe błędy fittingów -> 500 z komunikatem
@app.exception_handler(FittingNotFoundError)
async def fitting_not_found_handler(request: Request, exc: FittingNotFoundError):
    return JSONResponse(status_code=404, content={"detail": f"Fitting {exc} not found"})


@app.exception_handler(FittingError)
async def fitting_error_handler(request: Request, exc: FittingError):
    return JSONResponse(status_code=500, content={"detail": f"{type(exc).__name__}: {exc}"})

# uvicorn app:app --reload --port 8000
