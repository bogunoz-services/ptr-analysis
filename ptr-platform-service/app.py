from contextlib import asynccontextmanager

import logging

from fastapi import Depends, FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from api.auth import get_current_user, init_auth
from api.cors import allowed_origins
from api.exceptions.fitting_exceptions import FittingError, FittingNotFoundError
from api.v1.fittings import router as fittings_router
from infrastructure.database.init import init_database


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_auth()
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
    allow_origins=allowed_origins(),
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Każdy endpoint API wymaga ważnego tokenu Firebase
app.include_router(fittings_router, dependencies=[Depends(get_current_user)])

logger = logging.getLogger(__name__)


# Brak wyniku o danym hashu -> 404, pozostałe błędy fittingów -> 500.
# Szczegóły błędu (np. z bazy) trafiają tylko do logów, nie do klienta.
@app.exception_handler(FittingNotFoundError)
async def fitting_not_found_handler(request: Request, exc: FittingNotFoundError):
    return JSONResponse(status_code=404, content={"detail": f"Fitting {exc} not found"})


@app.exception_handler(FittingError)
async def fitting_error_handler(request: Request, exc: FittingError):
    logger.error("%s: %s", type(exc).__name__, exc, exc_info=exc)
    return JSONResponse(status_code=500, content={"detail": type(exc).__name__})

@app.get("/health")
async def health():
    return {"status": "ok"}

# uvicorn app:app --reload --port 8000
