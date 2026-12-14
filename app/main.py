import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request, status
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app import models  # noqa: F401  (registers tables on Base.metadata)
from app.agent.multi import ConfirmationStateError, bank_graph_lifespan
from app.api import router
from app.auth import jwt_secret
from app.auth import router as auth_router
from app.chat import router as chat_router
from app.db import Base, engine
from app.redaction import RedactingFilter
from app.services.errors import InvalidInputError, NotFoundError
from app.sessions import router as sessions_router


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    jwt_secret()  # fail at startup, not at the first login, when the signing key is missing
    Base.metadata.create_all(engine)
    async with bank_graph_lifespan():  # conversation store and multi-agent graph
        yield


# Request paths carry account numbers (/accounts/ACC1011/balance); mask them in the access log.
# Uvicorn sets up its loggers before it imports this module, so the filter is not replaced.
logging.getLogger("uvicorn.access").addFilter(RedactingFilter())

app = FastAPI(title="BankBot", version="0.1.0", lifespan=lifespan)
app.include_router(auth_router)
app.include_router(router)
app.include_router(chat_router)
app.include_router(sessions_router)

# The web UI is three static files. They hold no customer data, so they need no token;
# every call the page makes to the API carries the customer's bearer token.
STATIC_DIR = Path(__file__).parent / "static"
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

# Scripts, styles and requests are limited to this origin, so injected markup cannot load
# outside code or send data elsewhere. The page itself uses no inline script or style.
UI_HEADERS = {
    "Content-Security-Policy": (
        "default-src 'self'; script-src 'self'; style-src 'self'; connect-src 'self'; "
        "img-src 'self' data:; frame-ancestors 'none'; base-uri 'none'; form-action 'self'"
    ),
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
}


@app.exception_handler(NotFoundError)
async def not_found_handler(_: Request, exc: NotFoundError) -> JSONResponse:
    return JSONResponse(status_code=status.HTTP_404_NOT_FOUND, content={"detail": str(exc)})


@app.exception_handler(ConfirmationStateError)
async def confirmation_state_handler(_: Request, exc: ConfirmationStateError) -> JSONResponse:
    return JSONResponse(status_code=status.HTTP_409_CONFLICT, content={"detail": str(exc)})


@app.exception_handler(InvalidInputError)
async def invalid_input_handler(_: Request, exc: InvalidInputError) -> JSONResponse:
    return JSONResponse(status_code=status.HTTP_400_BAD_REQUEST, content={"detail": str(exc)})


@app.get("/health")
def health() -> dict[str, str]:
    """Liveness check: returns ok when the server is up."""
    return {"status": "ok"}


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    """The web UI: login form and chat page."""
    return FileResponse(STATIC_DIR / "index.html", headers=UI_HEADERS)
